"""One-pass merge + fake quantization of the feature-transformer weight.

``ComposedFeatureTransformer.merged_weight_and_bias`` builds the effective weight as
``cat([f.merged_weight() for f in features])``, each ``weight + table[row_map] + ...`` over the feature's
virtual weight tables (InputFeature.virtual_factors), and fake-quantizes it with the STE
``hard + (x - x.detach())``. For the default model that is a ~570 MB tensor, and the chain of
gather / add / cat / mul / round / div / sub / add makes about eight full passes over it every step,
plus their backward. Here one kernel writes ``round((w + v0 + v1 + ...) * s) * (1 / s)`` per feature
straight into the merged tensor, and the backward hands each weight its slice of the merged gradient
(the STE gradient is the identity) and each table that slice summed over the rows sharing it
(InputFeature.factor_grads).

The result is bit-identical to the reference chain: the tables are added in the same order, PyTorch's
CUDA ``mul``/``div`` by a Python scalar compute in fp32 with ``float(s)`` and ``float(1) / float(s)``,
``round`` is round-half-to-even (``rint``) and ``x - x.detach()`` is exactly zero. The gradient of a
table broadcast over the rows is the same sum that broadcasting's backward performs; that of a table
with a row map is the same sum in another order.
"""

from __future__ import annotations

import numpy as np
import torch

from ...cupy_utils import HAS_CUPY, compile_kernel, cupy_stream

# Virtual weight tables per feature the kernel takes.
MAX_FACTORS = 3

_SRC = r"""
#define ADD_FACTOR(v, m)                                           \
    if (v != nullptr && m[r] >= 0) {                               \
        const float4 a = v[(long long)m[r] * cols4 + c];           \
        x.x = x.x + a.x; x.y = x.y + a.y; x.z = x.z + a.z; x.w = x.w + a.w; \
    }

// out = w + v0[m0] + v1[m1] + v2[m2] by rows (a table is skipped where its map is negative, and
// altogether when its pointer is null), then rint(out * s) * inv when quantize is set. 16 B per access.
extern "C" __global__ void merge_quant(float4* __restrict__ out, const float4* __restrict__ w,
                                       int rows, int cols4,
                                       const float4* __restrict__ v0, const int* __restrict__ m0,
                                       const float4* __restrict__ v1, const int* __restrict__ m1,
                                       const float4* __restrict__ v2, const int* __restrict__ m2,
                                       float s, float inv, int quantize) {
    const int n4 = rows * cols4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
        const int r = i / cols4, c = i - r * cols4;
        float4 x = w[i];
        ADD_FACTOR(v0, m0)
        ADD_FACTOR(v1, m1)
        ADD_FACTOR(v2, m2)
        if (quantize)
            x = make_float4(rintf(x.x * s) * inv, rintf(x.y * s) * inv, rintf(x.z * s) * inv, rintf(x.w * s) * inv);
        out[i] = x;
    }
}
"""


# Grid of the kernel's grid-stride loop: enough blocks to occupy the GPU; the loop covers the rest.
_MAX_BLOCKS = 82 * 16


def _float4_addressable(t: torch.Tensor) -> bool:
    """A contiguous fp32 CUDA matrix that the kernel can read as 16-byte-aligned float4 rows."""
    return (
        t.is_cuda
        and t.dtype == torch.float32
        and t.is_contiguous()
        and t.dim() == 2
        and t.shape[1] % 4 == 0
        and t.data_ptr() % 16 == 0
        and t.numel() // 4 < 2**31
    )


def usable(features) -> bool:
    """Whether the kernel can merge the weights of these features; otherwise the caller uses the
    reference chain."""
    return HAS_CUPY and all(
        _float4_addressable(f.weight)
        and len(f.virtual_factors()) <= MAX_FACTORS
        and all(_float4_addressable(table) for table, _ in f.virtual_factors())
        for f in features
    )


class _MergeFakeQuant(torch.autograd.Function):
    """params: the weight of every feature, each followed by its virtual weight tables."""

    @staticmethod
    @torch.compiler.disable
    def forward(ctx, scale, quantize, features, *params):
        s = np.float32(scale)
        inv = np.float32(1.0) / s
        cols = params[0].shape[1]
        out = torch.empty(
            sum(f.weight.shape[0] for f in features),
            cols,
            device=params[0].device,
            dtype=torch.float32,
        )
        r0 = 0
        with cupy_stream(out.device):
            kernel = compile_kernel(("merge_quant",), _SRC, "merge_quant")
            for f in features:
                w = f.weight
                if w.numel():
                    n4 = w.numel() // 4
                    ptrs = [
                        t.data_ptr() for factor in f.virtual_factors() for t in factor
                    ]
                    ptrs += [0] * (2 * MAX_FACTORS - len(ptrs))
                    kernel(
                        (min((n4 + 255) // 256, _MAX_BLOCKS),),
                        (256,),
                        (
                            out[r0:].data_ptr(),
                            w.data_ptr(),
                            np.int32(w.shape[0]),
                            np.int32(cols // 4),
                            *ptrs,
                            s,
                            inv,
                            np.int32(quantize),
                        ),
                    )
                r0 += w.shape[0]
        ctx.features = features
        return out

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        grads = []
        r0 = 0
        for f in ctx.features:
            g = grad[r0 : r0 + f.weight.shape[0]]
            r0 += f.weight.shape[0]
            grads += [g, *f.factor_grads(g)]
        return (None, None, None, *grads)


def merge_and_fake_quantize(features, scale, quantize: bool = True):
    params = [
        p for f in features for p in (f.weight, *(t for t, _ in f.virtual_factors()))
    ]
    return _MergeFakeQuant.apply(scale, quantize, features, *params)
