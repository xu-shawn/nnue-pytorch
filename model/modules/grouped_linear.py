"""Selected-bucket L1 matmul for the H100 master-net workload.

Only the requested K->N layer is evaluated: a per-bucket Triton matmul over
the rows routed to each bucket. A GPU row map and compact non-empty tile map
allow tiled forward and backward matmuls without sorting/copying the large
activation tensor, launching empty CTAs, or reading bucket sizes on the host.
Split reductions keep weight gradients parallel even when bucket populations
differ. Input gradients remain dense: fake quantization uses STE, so a
quantized zero can have a nonzero derivative.
"""

import cupy as cp
import torch
import triton as tr
import triton.language as tl

_route_kernels = {}
_tile_map_kernel = None


@torch.compiler.disable(recursive=False)
def _route_rows(indices, count):
    kernel = _route_kernels.get(count)
    if kernel is None:
        # One thread initializes/reserves each bucket, so count must be <= 256.
        # Specializing the constant preserves the original eight-bucket code.
        kernel = cp.RawKernel(
            f"#define BUCKETS {count}\n"
            + r"""
extern "C" __global__ void route(const long long* ids,int* rows,int* counts,int batch){
 __shared__ int used[BUCKETS],base[BUCKETS];
 int t=threadIdx.x,r=blockIdx.x*blockDim.x+t;
 if(t<BUCKETS)used[t]=0;
 __syncthreads();
 int b=0,pos=0;
 if(r<batch){b=ids[r];pos=atomicAdd(&used[b],1);}
 __syncthreads();
 if(t<BUCKETS)base[t]=atomicAdd(&counts[t],used[t]);
 __syncthreads();
 if(r<batch)rows[(long long)b*batch+base[b]+pos]=r;
}
""",
            "route",
        )
        _route_kernels[count] = kernel
    rows = torch.empty((count, len(indices)), device=indices.device, dtype=torch.int32)
    counts = torch.zeros(count, device=indices.device, dtype=torch.int32)
    stream = cp.cuda.ExternalStream(
        torch.cuda.current_stream(indices.device).cuda_stream
    )
    kernel(
        (tr.cdiv(len(indices), 256),),
        (256,),
        (indices.data_ptr(), rows.data_ptr(), counts.data_ptr(), len(indices)),
        stream=stream,
    )
    return rows, counts


@torch.compiler.disable(recursive=False)
def _build_tile_map(counts, batch: int, bm: int):
    """Build compact list of non-empty (bucket, m_tile) pairs on GPU with zero host sync.

    Upper bound on total tiles across all buckets is ceil(batch / bm) + count.
    """
    global _tile_map_kernel
    if _tile_map_kernel is None:
        _tile_map_kernel = cp.RawKernel(
            r"""
extern "C" __global__ void build_tile_map(
    const int* __restrict__ counts,
    int* __restrict__ tile_bucket,
    int* __restrict__ tile_p,
    int* __restrict__ num_tiles,
    int count,
    int bm) {
    if (threadIdx.x != 0) return;
    int total = 0;
    for (int b = 0; b < count; ++b) {
        int c = counts[b];
        int nt = (c + bm - 1) / bm;
        for (int p = 0; p < nt; ++p) {
            tile_bucket[total] = b;
            tile_p[total] = p;
            ++total;
        }
    }
    num_tiles[0] = total;
}
""",
            "build_tile_map",
        )
    count = counts.numel()
    max_tiles = tr.cdiv(batch, bm) + count
    tile_bucket = torch.empty(max_tiles, device=counts.device, dtype=torch.int32)
    tile_p = torch.empty(max_tiles, device=counts.device, dtype=torch.int32)
    num_tiles = torch.empty(1, device=counts.device, dtype=torch.int32)
    stream = cp.cuda.ExternalStream(
        torch.cuda.current_stream(counts.device).cuda_stream
    )
    _tile_map_kernel(
        (1,),
        (32,),
        (
            counts.data_ptr(),
            tile_bucket.data_ptr(),
            tile_p.data_ptr(),
            num_tiles.data_ptr(),
            count,
            bm,
        ),
        stream=stream,
    )
    return tile_bucket, tile_p, num_tiles, max_tiles


@tr.jit
def _bucketed_input_gradient(
    G,
    W,
    R,
    C,
    TB,
    TP,
    NT,
    DX,
    BATCH,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
):
    tid = tl.program_id(0)
    pk = tl.program_id(1)
    n_tiles = tl.load(NT)
    if tid < n_tiles:
        bucket = tl.load(TB + tid).to(tl.int64)
        p = tl.load(TP + tid)
        count = tl.load(C + bucket)
        m = p * BM + tl.arange(0, BM)
        k = pk * BK + tl.arange(0, BK)
        rows = tl.load(R + bucket * BATCH + m, m < count, 0).to(tl.int64)
        acc = tl.zeros((BM, BK), dtype=tl.float32)
        for n0 in range(0, N, BN):
            n = n0 + tl.arange(0, BN)
            g = tl.load(
                G + rows[:, None] * N + n[None, :],
                (m[:, None] < count) & (n[None, :] < N),
                0.0,
            )
            w = tl.load(
                W + (bucket * N + n[:, None]) * K + k[None, :],
                (n[:, None] < N) & (k[None, :] < K),
                0.0,
            )
            acc = tl.dot(g, w, acc, input_precision=PRECISION)
        tl.store(
            DX + rows[:, None] * K + k[None, :],
            acc,
            (m[:, None] < count) & (k[None, :] < K),
        )


@tr.jit
def _bucketed_weight_gradient(
    X,
    G,
    R,
    C,
    P,
    BATCH,
    K: tl.constexpr,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    N_TILES: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pk = tl.program_id(0)
    bs_n = tl.program_id(1)
    pn = bs_n % N_TILES
    b = bs_n // N_TILES
    s = tl.program_id(2)
    b64 = b.to(tl.int64)
    s64 = s.to(tl.int64)
    k = pk * BK + tl.arange(0, BK)
    n = pn * BN + tl.arange(0, BN)
    mi = tl.arange(0, BM)
    count = tl.load(C + b)
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    for start in range(s * BM, count, BM * SPLIT):
        m = start + mi
        rows = tl.load(R + b64 * BATCH + m, m < count, 0).to(tl.int64)
        x = tl.load(
            X + rows[:, None] * K + k[None, :],
            (m[:, None] < count) & (k[None, :] < K),
            0.0,
        )
        g = tl.load(
            G + rows[None, :] * N + n[:, None],
            (m[None, :] < count) & (n[:, None] < N),
            0.0,
        )
        acc = tl.dot(g, x, acc, input_precision=PRECISION)
    tl.store(
        P + ((b64 * SPLIT + s64) * N + n[:, None].to(tl.int64)) * K + k[None, :],
        acc,
        (n[:, None] < N) & (k[None, :] < K),
    )


@tr.jit
def _sum_gradient_partials(
    P,
    W,
    K: tl.constexpr,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    b64 = b.to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    nk: tl.constexpr = N * K
    p_base = P + b64 * SPLIT * nk
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, SPLIT):
        acc += tl.load(p_base + s * nk + i, i < nk, 0.0)
    tl.store(W + b64 * nk + i, acc, i < nk)


@tr.jit
def _bucketed_forward(
    X,
    W,
    BIAS,
    R,
    C,
    TB,
    TP,
    NT,
    OUT,
    BATCH,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
    SEPARATE_CHUNKS: tl.constexpr,
):
    tid = tl.program_id(0)
    pn = tl.program_id(1)
    n_tiles = tl.load(NT)
    if tid < n_tiles:
        bucket = tl.load(TB + tid).to(tl.int64)
        p = tl.load(TP + tid)
        count = tl.load(C + bucket)
        m = p * BM + tl.arange(0, BM)
        rows = tl.load(R + bucket * BATCH + m, m < count, 0).to(tl.int64)
        n = pn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            x = tl.load(
                X + rows[:, None] * K + k[None, :],
                (m[:, None] < count) & (k[None, :] < K),
                0.0,
            )
            w = tl.load(
                W + (bucket * N + n[None, :]) * K + k[:, None],
                (n[None, :] < N) & (k[:, None] < K),
                0.0,
            )
            if SEPARATE_CHUNKS:
                part = tl.dot(x, w, input_precision=PRECISION)
                # identity asm keeps the per-chunk sum separate (no fusion into one long chain)
                part = tl.inline_asm_elementwise(
                    "mov.b32 $0, $1;",
                    "=r,r",
                    [part],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                acc += part
            else:
                acc = tl.dot(x, w, acc, input_precision=PRECISION)
        b = tl.load(BIAS + bucket * N + n, n < N, 0.0)
        tl.store(
            OUT + rows[:, None] * N + n[None, :],
            acc + b[None, :],
            (m[:, None] < count) & (n[None, :] < N),
        )


def _forward(x, weight, bias, rows, counts, use_tf32=False):
    """Per-bucket matmul over the routed rows using a compact non-empty tile map."""
    batch, k = x.shape
    count = counts.numel()  # Tensor metadata; no GPU-to-CPU synchronization.
    n = weight.shape[0] // count
    out = torch.empty((batch, n), device=x.device, dtype=x.dtype)
    precision = "tf32" if use_tf32 else "ieee"
    if k <= 2048 and n <= 32 and not use_tf32:
        bm, bk, bn, num_warps, separate = 128, 16, max(16, tr.next_power_of_2(n)), 2, True
    elif n <= 32:
        bm, bk, bn, num_warps, separate = 128, 64, max(16, tr.next_power_of_2(n)), 4, False
    elif n <= 64:
        bm, bk, bn, num_warps, separate = 64, 64, 64, 4, False
    else:
        # 64x128 tile with 8 warps keeps 32 acc regs/thread and reads X once.
        bm, bk, bn, num_warps, separate = 64, 64, 128, 8, False
    n_tiles = tr.cdiv(n, bn)
    tb, tp, nt, max_tiles = _build_tile_map(counts, batch, bm)
    _bucketed_forward[(max_tiles, n_tiles)](
        x,
        weight,
        bias,
        rows,
        counts,
        tb,
        tp,
        nt,
        out,
        batch,
        k,
        n,
        bm,
        bk,
        bn,
        precision,
        separate,
        num_warps=num_warps,
    )
    return out


def _input_gradient(g, w, rows, counts, k, use_tf32=False):
    batch = len(g)
    n = g.shape[1]
    bn = min(64, max(16, tr.next_power_of_2(n)))
    if k > 2048 and n >= 64:
        bm, bk, num_warps = 64, 128, 8
    elif bn >= 64:
        bm, bk, num_warps = 64, 64, 4
    else:
        bm, bk, num_warps = 128, 64, 4
    precision = "tf32" if use_tf32 else "ieee"
    out = torch.empty((batch, k), device=g.device, dtype=g.dtype)
    tb, tp, nt, max_tiles = _build_tile_map(counts, batch, bm)
    _bucketed_input_gradient[(max_tiles, tr.cdiv(k, bk))](
        g,
        w,
        rows,
        counts,
        tb,
        tp,
        nt,
        out,
        batch,
        k,
        n,
        bm,
        bk,
        bn,
        precision,
        num_warps=num_warps,
    )
    return out


def _weight_and_bias_gradient(x, g, rows, counts, indices, use_tf32=False):
    batch, k = x.shape
    n = g.shape[1]
    count = counts.numel()  # Tensor metadata; no GPU-to-CPU synchronization.
    bn = min(64, max(16, tr.next_power_of_2(n)))
    n_tiles = tr.cdiv(n, bn)
    precision = "tf32" if use_tf32 else "ieee"
    if k > 2048:
        split, bm, bk = 4, 64, 64
    else:
        split, bm, bk = 16, 32, 32
    p = torch.empty((count, split, n, k), device=x.device, dtype=x.dtype)
    w = torch.empty((count * n, k), device=x.device, dtype=x.dtype)
    _bucketed_weight_gradient[(tr.cdiv(k, bk), count * n_tiles, split)](
        x,
        g,
        rows,
        counts,
        p,
        batch,
        k,
        n,
        split,
        bm,
        bk,
        bn,
        n_tiles,
        precision,
        num_warps=4,
    )
    _sum_gradient_partials[(count, tr.cdiv(n * k, 256))](
        p, w, k, n, split, 256, num_warps=4
    )
    b = torch.zeros((count, n), device=g.device, dtype=g.dtype)
    b.index_add_(0, indices, g)
    return w, b.reshape(-1)


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, indices, count, use_tf32):
        x = x.contiguous()
        weight = weight.contiguous()
        indices = indices.flatten().to(torch.int64).contiguous()
        rows, counts = _route_rows(indices, count)
        ctx.use_tf32 = use_tf32
        ctx.save_for_backward(x, weight, rows, counts, indices)
        return _forward(x, weight, bias.contiguous(), rows, counts, use_tf32=use_tf32)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, rows, counts, indices = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        use_tf32 = ctx.use_tf32
        # Quantized zero activations still need dense STE input gradients.
        grad_input = _input_gradient(
            grad_output, weight, rows, counts, x.shape[1], use_tf32=use_tf32
        )
        grad_weight, grad_bias = _weight_and_bias_gradient(
            x, grad_output, rows, counts, indices, use_tf32=use_tf32
        )
        return grad_input, grad_weight, grad_bias, None, None, None


# Measured on GH200 (batch 32768, l2 32, widths 1024/1152, fwd+bwd): the dense
# all-buckets cuBLAS path is fastest through 16 stacks (~0.62 ms/step vs ~0.80
# at count 8); the bucketed kernels win from 32 stacks (~0.94 vs ~1.00) and
# scale far better (count 128: ~1.6 vs ~3.4).
_GROUPED_L1_MIN_COUNT = 32


def grouped_l1_preferred(count: int) -> bool:
    """Whether the bucketed kernels should replace the dense path at this count."""
    return count >= _GROUPED_L1_MIN_COUNT


def grouped_l1_applicable(x, weight, bias, count: int) -> bool:
    """Whether the bucketed kernels can replace ``F.linear(x, weight, bias)`` followed by
    ``select_output``: FP32 K->N, N <= 128, K a multiple of 64 (the kernels' K blocks are
    16/32/64 wide), and a bucket count the router supports (one thread per bucket). The
    caller decides whether the bucketed path wins at this count (grouped_l1_preferred)."""
    if grouped_l1 is None or count < 1:
        return False
    k = weight.shape[1]
    n = weight.shape[0] // count
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == weight.dtype == bias.dtype == torch.float32
        and not torch.is_autocast_enabled()
        and weight.shape[0] == n * count
        and 64 <= k <= 16384
        and k % 64 == 0
        and 1 <= n <= 128
        and count <= 256
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] == k
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )


@torch.compiler.disable
def grouped_l1(x, weight, bias, indices, count=8, use_tf32=False):
    """FP32 K->N linear, 1 <= N <= 128, 1 <= count <= 256; indices in [0, count).

    Bucket counts stay on the GPU. Parameters and output row order are identical
    to a dense K->(count*N) linear followed by selection. First-order training only,
    as with the custom feature transformer. The caller handles other shapes.
    """
    return _GroupedLinear.apply(x, weight, bias, indices, count, use_tf32)
