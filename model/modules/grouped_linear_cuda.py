"""Fast CUDA/CuPy bucketed linear kernels with compact active-tile scheduling,
TF32 Tensor Core MMA (sm_80+), and specialized N=1 matvec.

Replaces empty-block grid launches and per-layer routing with:
  1. One compact bucket plan per LayerStacks forward: perm[B] + offsets[count+1] +
     active tile descriptors (bucket, base, len). Zero empty thread blocks.
  2. Bucket-contiguous intermediate activations through l1 -> l2 -> output, scattering
     only the (B, 1) output back to position order.
  3. Native mma.sync.aligned.m16n8k8 TF32 Tensor Core kernels when allow_tf32 is enabled
     (bit-identical to IEEE fp32 under quantized forward; see test_tf32_parity.py).
  4. Specialized N=1 matvec kernels for the output layer.
  5. Fused dW + dB weight-gradient kernel using active tiles + atomicAdd, eliminating
     the 193 MB partial buffer and two extra kernel launches per layer.
  6. torch.library.custom_op wrappers for zero torch.compile graph breaks.
"""

from __future__ import annotations

import numpy as np
import torch

from ..cupy_utils import HAS_CUPY, compile_kernel, cupy_stream

BM = 64  # rows per active tile

_TYPES = (
    "typedef int int32_t; typedef unsigned int uint32_t; typedef long long int64_t;\n"
)

_PLAN_SRC = r"""
// Pass 1: count rows per bucket and assign each row its local index within its bucket.
extern "C" __global__ void bucket_hist_pos(
    const int64_t* __restrict__ ids,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ local_pos,
    const int32_t batch
) {
    __shared__ int32_t used[BUCKETS], base[BUCKETS];
    const int t = threadIdx.x;
    const int r = blockIdx.x * blockDim.x + t;
    if (t < BUCKETS) used[t] = 0;
    __syncthreads();
    int b = 0, pos = 0;
    if (r < batch) {
        b = (int)ids[r];
        pos = atomicAdd(&used[b], 1);
    }
    __syncthreads();
    if (t < BUCKETS) base[t] = atomicAdd(&counts[t], used[t]);
    __syncthreads();
    if (r < batch) local_pos[r] = base[b] + pos;
}

// Pass 2 (1 block of 256 threads): prefix-sum bucket counts -> offsets, build compact
// active tile list (bucket, base, len) for tiles of BM rows.
extern "C" __global__ void bucket_prefix_tiles(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_bucket,
    int32_t* __restrict__ tile_base,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ num_tiles
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[257];
    __shared__ int32_t s_toff[257];
    const int t = threadIdx.x;
    const int c = t < BUCKETS ? counts[t] : 0;
    s_cnt[t] = c;
    __syncthreads();
    if (t == 0) {
        int acc = 0, tacc = 0;
        for (int b = 0; b < BUCKETS; ++b) {
            s_off[b] = acc;
            s_toff[b] = tacc;
            int cb = s_cnt[b];
            acc += cb;
            tacc += (cb + BM_TILE - 1) / BM_TILE;
        }
        s_off[BUCKETS] = acc;
        s_toff[BUCKETS] = tacc;
        num_tiles[0] = tacc;
    }
    __syncthreads();
    if (t <= BUCKETS) offsets[t] = s_off[t];
    if (t < BUCKETS) {
        const int cb = s_cnt[t];
        const int ob = s_off[t];
        const int tb = s_toff[t];
        const int nt = (cb + BM_TILE - 1) / BM_TILE;
        for (int i = 0; i < nt; ++i) {
            const int start = i * BM_TILE;
            tile_bucket[tb + i] = t;
            tile_base[tb + i] = ob + start;
            tile_len[tb + i] = min(BM_TILE, cb - start);
        }
    }
}

// Pass 3: scatter row indices into compact bucket-contiguous permutation perm[0..batch-1].
extern "C" __global__ void bucket_scatter_perm(
    const int64_t* __restrict__ ids,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ local_pos,
    int32_t* __restrict__ perm,
    const int32_t batch
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < batch) {
        const int b = (int)ids[r];
        perm[offsets[b] + local_pos[r]] = r;
    }
}
"""

_PERM_1D_SRC = r"""
extern "C" __global__ void scatter_1d_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ perm,
    float* __restrict__ dst,
    const int32_t batch
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch) dst[perm[i]] = src[i];
}

extern "C" __global__ void gather_1d_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ perm,
    float* __restrict__ dst,
    const int32_t batch
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch) dst[i] = src[perm[i]];
}
"""

_MATVEC_SRC = r"""
// Specialized N=1 bucketed linear kernels (K is a multiple of 4, <= 4096).
// Forward: one block per active tile (up to BM=64 rows), 64 threads (1 thread per row).
extern "C" __global__ void __launch_bounds__(64) bucket_matvec_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_bucket,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ out,
    const int32_t K,
    const int32_t gather_x,
    const int32_t scatter_y
) {
    extern __shared__ float sw[];
    const int t = blockIdx.x;
    if (t >= num_tiles[0]) return;
    const int b = tile_bucket[t];
    const int base = tile_base[t];
    const int len = tile_len[t];
    const int tid = threadIdx.x;

    const float* wb = w + (int64_t)b * K;
    for (int k = tid; k < K; k += 64) sw[k] = wb[k];
    __syncthreads();

    if (tid < len) {
        const int r_in = gather_x ? perm[base + tid] : (base + tid);
        const float4* xr = (const float4*)(x + (int64_t)r_in * K);
        const float4* wr = (const float4*)sw;
        const int k4 = K >> 2;
        float acc = 0.0f;
        for (int i = 0; i < k4; ++i) {
            float4 xv = xr[i];
            float4 wv = wr[i];
            acc = fmaf(xv.x, wv.x, acc);
            acc = fmaf(xv.y, wv.y, acc);
            acc = fmaf(xv.z, wv.z, acc);
            acc = fmaf(xv.w, wv.w, acc);
        }
        const int r_out = scatter_y ? perm[base + tid] : (base + tid);
        out[r_out] = acc + bias[b];
    }
}

// Backward dX for N=1: dx[r, k] = g[r] * w[b, k].
// Block of 128 threads handles all K columns across up to 64 rows in the tile.
extern "C" __global__ void __launch_bounds__(128) bucket_matvec_dx(
    const float* __restrict__ g,
    const float* __restrict__ w,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_bucket,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ dx,
    const int32_t K,
    const int32_t gather_g,
    const int32_t scatter_dx
) {
    extern __shared__ float sw[];
    const int t = blockIdx.x;
    if (t >= num_tiles[0]) return;
    const int b = tile_bucket[t];
    const int base = tile_base[t];
    const int len = tile_len[t];
    const int tid = threadIdx.x;

    const float* wb = w + (int64_t)b * K;
    for (int k = tid; k < K; k += 128) sw[k] = wb[k];
    __syncthreads();

    const int k4 = K >> 2;
    const float4* wr = (const float4*)sw;
    const int total4 = len * k4;
    for (int idx = tid; idx < total4; idx += 128) {
        const int m = idx / k4;
        const int j = idx - m * k4;
        const int r_g = gather_g ? perm[base + m] : (base + m);
        const int r_dx = scatter_dx ? perm[base + m] : (base + m);
        const float gv = g[r_g];
        const float4 wv = wr[j];
        ((float4*)(dx + (int64_t)r_dx * K))[j] =
            make_float4(gv * wv.x, gv * wv.y, gv * wv.z, gv * wv.w);
    }
}

// Backward dW and dB for N=1: one block per active tile, 128 threads accumulate over rows.
extern "C" __global__ void __launch_bounds__(128) bucket_matvec_dw(
    const float* __restrict__ x,
    const float* __restrict__ g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_bucket,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ dw,
    float* __restrict__ db,
    const int32_t K,
    const int32_t gather_x,
    const int32_t gather_g
) {
    __shared__ float sg[64];
    const int t = blockIdx.x;
    if (t >= num_tiles[0]) return;
    const int b = tile_bucket[t];
    const int base = tile_base[t];
    const int len = tile_len[t];
    const int tid = threadIdx.x;

    if (tid < len) {
        const int r_g = gather_g ? perm[base + tid] : (base + tid);
        sg[tid] = g[r_g];
    }
    __syncthreads();

    if (tid == 0) {
        float bs = 0.0f;
        for (int m = 0; m < len; ++m) bs += sg[m];
        if (bs != 0.0f) atomicAdd(&db[b], bs);
    }

    for (int k = tid; k < K; k += 128) {
        float acc = 0.0f;
        for (int m = 0; m < len; ++m) {
            const int r_x = gather_x ? perm[base + m] : (base + m);
            acc = fmaf(sg[m], x[(int64_t)r_x * K + k], acc);
        }
        if (acc != 0.0f) atomicAdd(&dw[(int64_t)b * K + k], acc);
    }
}
"""

_MMA_TF32_SRC = r"""
// TF32 Tensor Core (mma.sync.aligned.m16n8k8) compact bucketed GEMMs (sm_80+).
// Requires K % 32 == 0, BM = 64.

static __device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ void mma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Forward: Y[64, 32] = X[64, K] @ W[32, K]^T + bias[32]
// Grid: (max_tiles, cdiv(N, 32)), Block: 128 threads (4 warps, each owns 16x32).
extern "C" __global__ void __launch_bounds__(128) bucket_tf32_fwd(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ BIAS,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_bucket,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ OUT,
    const int32_t K,
    const int32_t N,
    const int32_t gather_x,
    const int32_t scatter_y
) {
    const int t = blockIdx.x;
    if (t >= num_tiles[0]) return;
    const int b = tile_bucket[t];
    const int base = tile_base[t];
    const int len = tile_len[t];
    const int n0 = blockIdx.y * 32;

    // Padded strides (36 floats = 144 B) eliminate shared-memory bank conflicts.
    __shared__ float sA[64][36];
    __shared__ float sB[32][36];
    __shared__ int32_t s_row[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;    // 0..7
    const int tg = lane & 3;      // 0..3

    if (tid < 64) {
        s_row[tid] = tid < len ? (gather_x ? perm[base + tid] : (base + tid)) : -1;
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[ni][j] = 0.0f;

    const int m0 = warp * 16;
    const float* wb_base = W + (int64_t)(b * N + n0) * K;

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load sA[64][32] using 128 threads x 4 float4 loads = 512 float4 = 64*32 floats.
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx4 = tid + iter * 128;   // 0..511
            const int m = idx4 >> 3;             // 0..63
            const int k4 = (idx4 & 7) << 2;      // 0, 4, ..., 28
            const int r = s_row[m];
            float4 v = (r >= 0) ? __ldg((const float4*)(X + (int64_t)r * K + k0 + k4))
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4*)(&sA[m][k4]) = v;
        }
        // Load sB[32][32] using 128 threads x 2 float4 loads = 256 float4 = 32*32 floats.
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx4 = tid + iter * 128;   // 0..255
            const int nl = idx4 >> 3;            // 0..31
            const int k4 = (idx4 & 7) << 2;
            float4 v = (n0 + nl < N) ? __ldg((const float4*)(wb_base + (int64_t)nl * K + k0 + k4))
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4*)(&sB[nl][k4]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            uint32_t a0 = f32_to_tf32(sA[m0 + gid][kk + tg]);
            uint32_t a1 = f32_to_tf32(sA[m0 + gid + 8][kk + tg]);
            uint32_t a2 = f32_to_tf32(sA[m0 + gid][kk + tg + 4]);
            uint32_t a3 = f32_to_tf32(sA[m0 + gid + 8][kk + tg + 4]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0 = f32_to_tf32(sB[ni * 8 + gid][kk + tg]);
                uint32_t b1 = f32_to_tf32(sB[ni * 8 + gid][kk + tg + 4]);
                mma_m16n8k8(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                            a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float* bb = BIAS + b * N + n0;
    const int r0 = m0 + gid;
    const int r1 = m0 + gid + 8;
    const int out_r0 = r0 < len ? (scatter_y ? perm[base + r0] : (base + r0)) : -1;
    const int out_r1 = r1 < len ? (scatter_y ? perm[base + r1] : (base + r1)) : -1;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = ni * 8 + tg * 2;
        const int c1 = c0 + 1;
        const float bias0 = (n0 + c0 < N) ? bb[c0] : 0.0f;
        const float bias1 = (n0 + c1 < N) ? bb[c1] : 0.0f;
        if (out_r0 >= 0) {
            if (n0 + c0 < N) OUT[(int64_t)out_r0 * N + n0 + c0] = acc[ni][0] + bias0;
            if (n0 + c1 < N) OUT[(int64_t)out_r0 * N + n0 + c1] = acc[ni][1] + bias1;
        }
        if (out_r1 >= 0) {
            if (n0 + c0 < N) OUT[(int64_t)out_r1 * N + n0 + c0] = acc[ni][2] + bias0;
            if (n0 + c1 < N) OUT[(int64_t)out_r1 * N + n0 + c1] = acc[ni][3] + bias1;
        }
    }
}

// Backward dX: DX[64, 64] = G[64, N] @ W[N, 64]
// Grid: (max_tiles, K / 64), Block: 256 threads (8 warps: 4 along M x 2 along K, each 16x32).
extern "C" __global__ void __launch_bounds__(256) bucket_tf32_dx(
    const float* __restrict__ G,
    const float* __restrict__ W,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_bucket,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ DX,
    const int32_t K,
    const int32_t N,
    const int32_t gather_g,
    const int32_t scatter_dx
) {
    const int t = blockIdx.x;
    if (t >= num_tiles[0]) return;
    const int b = tile_bucket[t];
    const int base = tile_base[t];
    const int len = tile_len[t];
    const int k0 = blockIdx.y * 64;

    __shared__ float sG[64][36];
    __shared__ float sWT[64][36];   // sWT[k_local][n_local]
    __shared__ int32_t s_grow[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int wm = warp >> 1;        // 0..3 -> m0 = wm * 16
    const int wk = warp & 1;         // 0..1 -> kw = wk * 32

    if (tid < 64) {
        s_grow[tid] = tid < len ? (gather_g ? perm[base + tid] : (base + tid)) : -1;
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[ki][j] = 0.0f;

    const int m0 = wm * 16;
    const int kw = wk * 32;

    for (int n0 = 0; n0 < N; n0 += 32) {
        // Load sG[64][32]: 256 threads x 8 floats (64*32 = 2048 floats).
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = tid + iter * 256;
            const int m = idx >> 5;
            const int nl = idx & 31;
            const int r = s_grow[m];
            sG[m][nl] = (r >= 0 && n0 + nl < N) ? __ldg(&G[(int64_t)r * N + n0 + nl]) : 0.0f;
        }
        // Load W[n0..n0+31, k0..k0+63] into sWT[k_local][n_local] using float4 loads!
        // 32 * 16 = 512 float4s -> 256 threads x 2 float4 loads.
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx4 = tid + iter * 256;   // 0..511
            const int nl = idx4 >> 4;            // 0..31
            const int k4 = (idx4 & 15) << 2;     // 0, 4, ..., 60
            float4 v = (n0 + nl < N)
                ? __ldg((const float4*)(W + (int64_t)(b * N + n0 + nl) * K + k0 + k4))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sWT[k4 + 0][nl] = v.x;
            sWT[k4 + 1][nl] = v.y;
            sWT[k4 + 2][nl] = v.z;
            sWT[k4 + 3][nl] = v.w;
        }
        __syncthreads();

#pragma unroll
        for (int nn = 0; nn < 32; nn += 8) {
            uint32_t a0 = f32_to_tf32(sG[m0 + gid][nn + tg]);
            uint32_t a1 = f32_to_tf32(sG[m0 + gid + 8][nn + tg]);
            uint32_t a2 = f32_to_tf32(sG[m0 + gid][nn + tg + 4]);
            uint32_t a3 = f32_to_tf32(sG[m0 + gid + 8][nn + tg + 4]);
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                uint32_t b0 = f32_to_tf32(sWT[kw + ki * 8 + gid][nn + tg]);
                uint32_t b1 = f32_to_tf32(sWT[kw + ki * 8 + gid][nn + tg + 4]);
                mma_m16n8k8(acc[ki][0], acc[ki][1], acc[ki][2], acc[ki][3],
                            a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int r0 = m0 + gid;
    const int r1 = m0 + gid + 8;
    const int dx_r0 = r0 < len ? (scatter_dx ? perm[base + r0] : (base + r0)) : -1;
    const int dx_r1 = r1 < len ? (scatter_dx ? perm[base + r1] : (base + r1)) : -1;

#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int c0 = k0 + kw + ki * 8 + tg * 2;
        if (dx_r0 >= 0) {
            *(float2*)(DX + (int64_t)dx_r0 * K + c0) = make_float2(acc[ki][0], acc[ki][1]);
        }
        if (dx_r1 >= 0) {
            *(float2*)(DX + (int64_t)dx_r1 * K + c0) = make_float2(acc[ki][2], acc[ki][3]);
        }
    }
}

// Backward dW + dB: dW[b, n0..n0+31, k0..k0+63] += G^T @ X, dB[b, n0..n0+31] += sum_m G
// Grid: (max_tiles, K / 64, cdiv(N, 32)), Block: 128 threads (4 warps: 2 along N x 2 along K).
extern "C" __global__ void __launch_bounds__(128) bucket_tf32_dw(
    const float* __restrict__ X,
    const float* __restrict__ G,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_bucket,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ num_tiles,
    float* __restrict__ DW,
    float* __restrict__ DB,
    const int32_t K,
    const int32_t N,
    const int32_t gather_x,
    const int32_t gather_g
) {
    const int t = blockIdx.x;
    if (t >= num_tiles[0]) return;
    const int b = tile_bucket[t];
    const int base = tile_base[t];
    const int len = tile_len[t];
    const int k0 = blockIdx.y * 64;
    const int n0 = blockIdx.z * 32;

    __shared__ float sGT[32][36];    // sGT[n_local][m_sub]
    __shared__ float sXT[64][36];    // sXT[k_local][m_sub]
    __shared__ int32_t s_xrow[64];
    __shared__ int32_t s_grow[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;       // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int wn = warp >> 1;        // 0..1 -> nw = wn * 16
    const int wk = warp & 1;         // 0..1 -> kw = wk * 32

    if (tid < 64) {
        if (tid < len) {
            const int p = (gather_x || gather_g) ? perm[base + tid] : (base + tid);
            s_xrow[tid] = gather_x ? p : (base + tid);
            s_grow[tid] = gather_g ? p : (base + tid);
        } else {
            s_xrow[tid] = -1;
            s_grow[tid] = -1;
        }
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[ki][j] = 0.0f;

    float bsum = 0.0f;
    const int nw = wn * 16;
    const int kw = wk * 32;

    for (int m_sub = 0; m_sub < len; m_sub += 32) {
        // Load sGT[32][32] from G[m_sub..m_sub+31, n0..n0+31]: 1024 floats / 128 = 8 per thread.
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = tid + iter * 128;
            const int ml = idx >> 5;         // 0..31
            const int nl = idx & 31;         // 0..31
            const int m = m_sub + ml;
            const int rg = m < len ? s_grow[m] : -1;
            sGT[nl][ml] = (rg >= 0 && n0 + nl < N) ? __ldg(&G[(int64_t)rg * N + n0 + nl]) : 0.0f;
        }
        // Load sXT[64][32] from X[m_sub..m_sub+31, k0..k0+63]: 512 float4 / 128 = 4 per thread.
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx4 = tid + iter * 128;   // 0..511
            const int ml = idx4 >> 4;            // 0..31
            const int k4 = (idx4 & 15) << 2;     // 0, 4, ..., 60
            const int m = m_sub + ml;
            const int rx = m < len ? s_xrow[m] : -1;
            float4 v = (rx >= 0) ? __ldg((const float4*)(X + (int64_t)rx * K + k0 + k4))
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sXT[k4 + 0][ml] = v.x;
            sXT[k4 + 1][ml] = v.y;
            sXT[k4 + 2][ml] = v.z;
            sXT[k4 + 3][ml] = v.w;
        }
        __syncthreads();

        if (blockIdx.y == 0 && tid < 32 && n0 + tid < N) {
            for (int ml = 0; ml < 32; ++ml) bsum += sGT[tid][ml];
        }

#pragma unroll
        for (int mm = 0; mm < 32; mm += 8) {
            uint32_t a0 = f32_to_tf32(sGT[nw + gid][mm + tg]);
            uint32_t a1 = f32_to_tf32(sGT[nw + gid + 8][mm + tg]);
            uint32_t a2 = f32_to_tf32(sGT[nw + gid][mm + tg + 4]);
            uint32_t a3 = f32_to_tf32(sGT[nw + gid + 8][mm + tg + 4]);
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                uint32_t b0 = f32_to_tf32(sXT[kw + ki * 8 + gid][mm + tg]);
                uint32_t b1 = f32_to_tf32(sXT[kw + ki * 8 + gid][mm + tg + 4]);
                mma_m16n8k8(acc[ki][0], acc[ki][1], acc[ki][2], acc[ki][3],
                            a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (blockIdx.y == 0 && tid < 32 && n0 + tid < N && bsum != 0.0f) {
        atomicAdd(&DB[b * N + n0 + tid], bsum);
    }

    const int n_r0 = n0 + nw + gid;
    const int n_r1 = n0 + nw + gid + 8;
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int c0 = k0 + kw + ki * 8 + tg * 2;
        if (n_r0 < N) {
            float* dst = DW + (int64_t)(b * N + n_r0) * K + c0;
            if (acc[ki][0] != 0.0f) atomicAdd(dst, acc[ki][0]);
            if (acc[ki][1] != 0.0f) atomicAdd(dst + 1, acc[ki][1]);
        }
        if (n_r1 < N) {
            float* dst = DW + (int64_t)(b * N + n_r1) * K + c0;
            if (acc[ki][2] != 0.0f) atomicAdd(dst, acc[ki][2]);
            if (acc[ki][3] != 0.0f) atomicAdd(dst + 1, acc[ki][3]);
        }
    }
}
"""


def _plan_kernels(count: int):
    defs = f"#define BUCKETS {count}\n#define BM_TILE {BM}\n"
    src = _TYPES + defs + _PLAN_SRC
    return (
        compile_kernel(("gl_hist", count), src, "bucket_hist_pos"),
        compile_kernel(("gl_prefix", count), src, "bucket_prefix_tiles"),
        compile_kernel(("gl_scatter", count), src, "bucket_scatter_perm"),
    )


def _perm_1d_kernels():
    src = _TYPES + _PERM_1D_SRC
    return (
        compile_kernel(("gl_scatter_1d",), src, "scatter_1d_f32"),
        compile_kernel(("gl_gather_1d",), src, "gather_1d_f32"),
    )


def _matvec_kernels():
    src = _TYPES + _MATVEC_SRC
    return (
        compile_kernel(("gl_mv_fwd",), src, "bucket_matvec_fwd"),
        compile_kernel(("gl_mv_dx",), src, "bucket_matvec_dx"),
        compile_kernel(("gl_mv_dw",), src, "bucket_matvec_dw"),
    )


def _mma_kernels():
    src = _TYPES + _MMA_TF32_SRC
    return (
        compile_kernel(("gl_mma_fwd",), src, "bucket_tf32_fwd"),
        compile_kernel(("gl_mma_dx",), src, "bucket_tf32_dx"),
        compile_kernel(("gl_mma_dw",), src, "bucket_tf32_dw"),
    )


def cuda_tf32_applicable(x, weight, bias, count: int) -> bool:
    """Whether the CuPy TF32/matvec bucketed kernels apply."""
    if not (HAS_CUPY and x.is_cuda and torch.version.hip is None):
        return False
    if count < 1 or count > 256:
        return False
    if (
        x.dtype != torch.float32
        or weight.dtype != torch.float32
        or bias.dtype != torch.float32
    ):
        return False
    if torch.is_autocast_enabled():
        return False
    k = weight.shape[1]
    n = weight.shape[0] // count
    if not (
        weight.shape[0] == n * count
        and 64 <= k <= 4096
        and k % 64 == 0
        and 1 <= n <= 128
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] == k
    ):
        return False
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        return False
    # N=1 matvec is exact FP32 FMA; N > 1 uses TF32 Tensor Cores so requires allow_tf32.
    return n == 1 or bool(torch.backends.cuda.matmul.allow_tf32)


@torch.library.custom_op("nnue::build_bucket_plan", mutates_args=())
def build_bucket_plan(
    indices: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build compact active-tile routing plan on GPU (zero host sync).

    Returns (perm, tile_bucket, tile_base, tile_len, num_tiles).
    """
    dev = indices.device
    ids = indices.flatten().to(torch.int64).contiguous()
    batch = ids.numel()
    max_tiles = (batch + BM - 1) // BM + count
    counts = torch.zeros(count, dtype=torch.int32, device=dev)
    local_pos = torch.empty(batch, dtype=torch.int32, device=dev)
    offsets = torch.empty(count + 1, dtype=torch.int32, device=dev)
    perm = torch.empty(batch, dtype=torch.int32, device=dev)
    tile_bucket = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_base = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_len = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    num_tiles = torch.empty(1, dtype=torch.int32, device=dev)

    k_hist, k_prefix, k_scatter = _plan_kernels(count)
    blocks = (batch + 255) // 256
    with cupy_stream(dev):
        if blocks > 0:
            k_hist(
                (blocks,),
                (256,),
                (
                    ids.data_ptr(),
                    counts.data_ptr(),
                    local_pos.data_ptr(),
                    np.int32(batch),
                ),
            )
        k_prefix(
            (1,),
            (256,),
            (
                counts.data_ptr(),
                offsets.data_ptr(),
                tile_bucket.data_ptr(),
                tile_base.data_ptr(),
                tile_len.data_ptr(),
                num_tiles.data_ptr(),
            ),
        )
        if blocks > 0:
            k_scatter(
                (blocks,),
                (256,),
                (
                    ids.data_ptr(),
                    offsets.data_ptr(),
                    local_pos.data_ptr(),
                    perm.data_ptr(),
                    np.int32(batch),
                ),
            )
    return perm, tile_bucket, tile_base, tile_len, num_tiles


@build_bucket_plan.register_fake
def _build_bucket_plan_fake(indices: torch.Tensor, count: int):
    dev = indices.device
    batch = indices.numel()
    max_tiles = (batch + BM - 1) // BM + count
    return (
        torch.empty(batch, dtype=torch.int32, device=dev),
        torch.empty(max_tiles, dtype=torch.int32, device=dev),
        torch.empty(max_tiles, dtype=torch.int32, device=dev),
        torch.empty(max_tiles, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.int32, device=dev),
    )


@torch.library.custom_op("nnue::scatter_1d_by_perm", mutates_args=())
def scatter_1d_by_perm(src: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    dev = src.device
    src_c = src.contiguous()
    batch = perm.numel()
    dst = torch.empty_like(src_c)
    if batch > 0:
        k_scatter, _ = _perm_1d_kernels()
        with cupy_stream(dev):
            k_scatter(
                ((batch + 255) // 256,),
                (256,),
                (src_c.data_ptr(), perm.data_ptr(), dst.data_ptr(), np.int32(batch)),
            )
    return dst


@scatter_1d_by_perm.register_fake
def _scatter_1d_by_perm_fake(src: torch.Tensor, perm: torch.Tensor):
    return torch.empty_like(src)


@torch.library.custom_op("nnue::gather_1d_by_perm", mutates_args=())
def gather_1d_by_perm(src: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    dev = src.device
    src_c = src.contiguous()
    batch = perm.numel()
    dst = torch.empty_like(src_c)
    if batch > 0:
        _, k_gather = _perm_1d_kernels()
        with cupy_stream(dev):
            k_gather(
                ((batch + 255) // 256,),
                (256,),
                (src_c.data_ptr(), perm.data_ptr(), dst.data_ptr(), np.int32(batch)),
            )
    return dst


@gather_1d_by_perm.register_fake
def _gather_1d_by_perm_fake(src: torch.Tensor, perm: torch.Tensor):
    return torch.empty_like(src)


def _scatter_setup_ctx(ctx, inputs, output):
    _, perm = inputs
    ctx.save_for_backward(perm)


def _scatter_bwd(ctx, grad_out):
    (perm,) = ctx.saved_tensors
    return gather_1d_by_perm(grad_out, perm), None


scatter_1d_by_perm.register_autograd(_scatter_bwd, setup_context=_scatter_setup_ctx)


@torch.library.custom_op("nnue::grouped_linear_planned_fwd", mutates_args=())
def grouped_linear_planned_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    perm: torch.Tensor,
    tile_bucket: torch.Tensor,
    tile_base: torch.Tensor,
    tile_len: torch.Tensor,
    num_tiles: torch.Tensor,
    count: int,
    gather_x: bool,
    scatter_y: bool,
) -> torch.Tensor:
    dev = x.device
    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    batch, k = x_c.shape
    n = w_c.shape[0] // count
    max_tiles = tile_bucket.numel()
    out = torch.empty((batch, n), dtype=torch.float32, device=dev)

    if batch == 0:
        return out

    with cupy_stream(dev):
        if n == 1:
            k_fwd, _, _ = _matvec_kernels()
            k_fwd(
                (max_tiles,),
                (64,),
                (
                    x_c.data_ptr(),
                    w_c.data_ptr(),
                    b_c.data_ptr(),
                    perm.data_ptr(),
                    tile_bucket.data_ptr(),
                    tile_base.data_ptr(),
                    tile_len.data_ptr(),
                    num_tiles.data_ptr(),
                    out.data_ptr(),
                    np.int32(k),
                    np.int32(1 if gather_x else 0),
                    np.int32(1 if scatter_y else 0),
                ),
                shared_mem=k * 4,
            )
        else:
            k_fwd, _, _ = _mma_kernels()
            k_fwd(
                (max_tiles, (n + 31) // 32),
                (128,),
                (
                    x_c.data_ptr(),
                    w_c.data_ptr(),
                    b_c.data_ptr(),
                    perm.data_ptr(),
                    tile_bucket.data_ptr(),
                    tile_base.data_ptr(),
                    tile_len.data_ptr(),
                    num_tiles.data_ptr(),
                    out.data_ptr(),
                    np.int32(k),
                    np.int32(n),
                    np.int32(1 if gather_x else 0),
                    np.int32(1 if scatter_y else 0),
                ),
            )
    return out


@grouped_linear_planned_fwd.register_fake
def _grouped_linear_planned_fwd_fake(
    x,
    weight,
    bias,
    perm,
    tile_bucket,
    tile_base,
    tile_len,
    num_tiles,
    count,
    gather_x,
    scatter_y,
):
    n = weight.shape[0] // count
    return torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)


@torch.library.custom_op("nnue::grouped_linear_planned_bwd", mutates_args=())
def grouped_linear_planned_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    perm: torch.Tensor,
    tile_bucket: torch.Tensor,
    tile_base: torch.Tensor,
    tile_len: torch.Tensor,
    num_tiles: torch.Tensor,
    count: int,
    gather_x: bool,
    scatter_y: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = x.device
    g_c = grad_out.contiguous()
    x_c = x.contiguous()
    w_c = weight.contiguous()
    batch, k = x_c.shape
    n = w_c.shape[0] // count
    max_tiles = tile_bucket.numel()

    dx = torch.empty((batch, k), dtype=torch.float32, device=dev)
    dw = torch.zeros((count * n, k), dtype=torch.float32, device=dev)
    db = torch.zeros(count * n, dtype=torch.float32, device=dev)

    if batch == 0:
        return dx, dw, db

    with cupy_stream(dev):
        if n == 1:
            _, k_dx, k_dw = _matvec_kernels()
            k_dx(
                (max_tiles,),
                (128,),
                (
                    g_c.data_ptr(),
                    w_c.data_ptr(),
                    perm.data_ptr(),
                    tile_bucket.data_ptr(),
                    tile_base.data_ptr(),
                    tile_len.data_ptr(),
                    num_tiles.data_ptr(),
                    dx.data_ptr(),
                    np.int32(k),
                    np.int32(1 if scatter_y else 0),
                    np.int32(1 if gather_x else 0),
                ),
                shared_mem=k * 4,
            )
            k_dw(
                (max_tiles,),
                (128,),
                (
                    x_c.data_ptr(),
                    g_c.data_ptr(),
                    perm.data_ptr(),
                    tile_bucket.data_ptr(),
                    tile_base.data_ptr(),
                    tile_len.data_ptr(),
                    num_tiles.data_ptr(),
                    dw.data_ptr(),
                    db.data_ptr(),
                    np.int32(k),
                    np.int32(1 if gather_x else 0),
                    np.int32(1 if scatter_y else 0),
                ),
            )
        else:
            _, k_dx, k_dw = _mma_kernels()
            k_dx(
                (max_tiles, k // 64),
                (256,),
                (
                    g_c.data_ptr(),
                    w_c.data_ptr(),
                    perm.data_ptr(),
                    tile_bucket.data_ptr(),
                    tile_base.data_ptr(),
                    tile_len.data_ptr(),
                    num_tiles.data_ptr(),
                    dx.data_ptr(),
                    np.int32(k),
                    np.int32(n),
                    np.int32(1 if scatter_y else 0),
                    np.int32(1 if gather_x else 0),
                ),
            )
            k_dw(
                (max_tiles, k // 64, (n + 31) // 32),
                (128,),
                (
                    x_c.data_ptr(),
                    g_c.data_ptr(),
                    perm.data_ptr(),
                    tile_bucket.data_ptr(),
                    tile_base.data_ptr(),
                    tile_len.data_ptr(),
                    num_tiles.data_ptr(),
                    dw.data_ptr(),
                    db.data_ptr(),
                    np.int32(k),
                    np.int32(n),
                    np.int32(1 if gather_x else 0),
                    np.int32(1 if scatter_y else 0),
                ),
            )
    return dx, dw, db


@grouped_linear_planned_bwd.register_fake
def _grouped_linear_planned_bwd_fake(
    grad_out,
    x,
    weight,
    perm,
    tile_bucket,
    tile_base,
    tile_len,
    num_tiles,
    count,
    gather_x,
    scatter_y,
):
    return (
        torch.empty_like(x),
        torch.empty_like(weight),
        torch.empty((weight.shape[0],), dtype=weight.dtype, device=weight.device),
    )


def _gl_setup_ctx(ctx, inputs, output):
    (
        x,
        weight,
        _bias,
        perm,
        tile_bucket,
        tile_base,
        tile_len,
        num_tiles,
        count,
        gather_x,
        scatter_y,
    ) = inputs
    ctx.save_for_backward(x, weight, perm, tile_bucket, tile_base, tile_len, num_tiles)
    ctx.count = int(count)
    ctx.gather_x = bool(gather_x)
    ctx.scatter_y = bool(scatter_y)


def _gl_bwd(ctx, grad_out):
    x, weight, perm, tile_bucket, tile_base, tile_len, num_tiles = ctx.saved_tensors
    dx, dw, db = grouped_linear_planned_bwd(
        grad_out,
        x,
        weight,
        perm,
        tile_bucket,
        tile_base,
        tile_len,
        num_tiles,
        ctx.count,
        ctx.gather_x,
        ctx.scatter_y,
    )
    return dx, dw, db, None, None, None, None, None, None, None, None


grouped_linear_planned_fwd.register_autograd(_gl_bwd, setup_context=_gl_setup_ctx)


def grouped_linear_cuda(x, weight, bias, indices, count: int) -> torch.Tensor:
    """Drop-in replacement for grouped_l1 using compact active tiles + TF32/matvec."""
    perm, tile_bucket, tile_base, tile_len, num_tiles = build_bucket_plan(
        indices, count
    )
    return grouped_linear_planned_fwd(
        x,
        weight,
        bias,
        perm,
        tile_bucket,
        tile_base,
        tile_len,
        num_tiles,
        count,
        True,
        True,
    )
