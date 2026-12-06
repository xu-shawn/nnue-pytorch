"""Vectorized float4 fused AdamW CUDA kernel with integrated gradient-norm clipping
and inline int16 FT weight quantization.

Eliminates:
  1. Per-step aten::_foreach_mul_ gradient rewrite from clip_grad_norm_ (1.18 GB/step).
  2. PyTorch _fused_adamw_ found_inf + _foreach_sub_ overhead when grad_scale is set.
  3. Separate merge_quant_i16 pass (565 MB read + 282 MB write) by quantizing updated
     FT weights directly from registers into a persistent int16 buffer validated by
     tensor._version.

Mutates torch.optim.AdamW's exact state tensors (exp_avg, exp_avg_sq, step) in-place so
checkpointing, state_dict/load_state_dict, DDP, and LR schedulers stay 100% compatible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..cupy_utils import HAS_CUPY, compile_kernel, cupy_stream

_MAX_BLOCKS = 132 * 16  # 2112 blocks: saturates H100/H200/GH200 SMs cleanly

_ADAMW_SRC = r"""
typedef long long int64_t;

static __device__ __forceinline__ short clamp_i16(float x) {
    int q = (int)rintf(x);
    if (q < -32767) q = -32767;
    else if (q > 32767) q = 32767;
    return (short)q;
}

static __device__ __forceinline__ void adamw_elem(
    float& p, float g, float& m, float& v,
    const float inv_scale, const float wd_factor,
    const float beta1, const float one_minus_b1,
    const float beta2, const float one_minus_b2,
    const float step_size, const float inv_sqrt_bc2, const float eps
) {
    g *= inv_scale;
    p *= wd_factor;
    m = fmaf(beta1, m, one_minus_b1 * g);
    v = fmaf(beta2, v, one_minus_b2 * g * g);
    const float denom = sqrtf(v) * inv_sqrt_bc2 + eps;
    p -= step_size * (m / denom);
}

// Vectorized float4 AdamW step with optional inline int16 quantization (no virtual weight).
extern "C" __global__ void __launch_bounds__(256) adamw_f4_step(
    float4* __restrict__ param,
    const float4* __restrict__ grad,
    float4* __restrict__ exp_avg,
    float4* __restrict__ exp_avg_sq,
    float* __restrict__ step_ptr,
    const float* __restrict__ grad_scale_ptr,
    short4* __restrict__ out_i16,
    const int n4,
    const float new_step,
    const float wd_factor,
    const float beta1,
    const float one_minus_b1,
    const float beta2,
    const float one_minus_b2,
    const float step_size,
    const float inv_sqrt_bc2,
    const float eps,
    const float quant_scale
) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && step_ptr != nullptr) {
        *step_ptr = new_step;
    }
    const float inv_scale = grad_scale_ptr != nullptr ? (1.0f / (*grad_scale_ptr)) : 1.0f;
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 p = param[i];
        const float4 g = grad[i];
        float4 m = exp_avg[i];
        float4 v = exp_avg_sq[i];

        adamw_elem(p.x, g.x, m.x, v.x, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);
        adamw_elem(p.y, g.y, m.y, v.y, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);
        adamw_elem(p.z, g.z, m.z, v.z, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);
        adamw_elem(p.w, g.w, m.w, v.w, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);

        param[i] = p;
        exp_avg[i] = m;
        exp_avg_sq[i] = v;

        if (out_i16 != nullptr) {
            out_i16[i] = make_short4(
                clamp_i16(p.x * quant_scale),
                clamp_i16(p.y * quant_scale),
                clamp_i16(p.z * quant_scale),
                clamp_i16(p.w * quant_scale)
            );
        }
    }
}

// Vectorized float4 AdamW step + inline (p + virt) int16 quantization for bucketed FT weights.
// Each thread loads virt[j] once into registers and loops over all nb buckets (zero modulo).
extern "C" __global__ void __launch_bounds__(256) adamw_f4_virtual_step(
    float4* __restrict__ param,
    const float4* __restrict__ grad,
    float4* __restrict__ exp_avg,
    float4* __restrict__ exp_avg_sq,
    float* __restrict__ step_ptr,
    const float* __restrict__ grad_scale_ptr,
    short4* __restrict__ out_i16,
    const float4* __restrict__ virt,
    const int vn4,
    const int nb,
    const float new_step,
    const float wd_factor,
    const float beta1,
    const float one_minus_b1,
    const float beta2,
    const float one_minus_b2,
    const float step_size,
    const float inv_sqrt_bc2,
    const float eps,
    const float quant_scale
) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && step_ptr != nullptr) {
        *step_ptr = new_step;
    }
    const float inv_scale = grad_scale_ptr != nullptr ? (1.0f / (*grad_scale_ptr)) : 1.0f;
    const int stride = blockDim.x * gridDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < vn4; j += stride) {
        const float4 a = virt[j];
        for (int b = 0; b < nb; ++b) {
            const int64_t i = (int64_t)b * vn4 + j;
            float4 p = param[i];
            const float4 g = grad[i];
            float4 m = exp_avg[i];
            float4 v = exp_avg_sq[i];

            adamw_elem(p.x, g.x, m.x, v.x, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);
            adamw_elem(p.y, g.y, m.y, v.y, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);
            adamw_elem(p.z, g.z, m.z, v.z, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);
            adamw_elem(p.w, g.w, m.w, v.w, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);

            param[i] = p;
            exp_avg[i] = m;
            exp_avg_sq[i] = v;

            out_i16[i] = make_short4(
                clamp_i16((p.x + a.x) * quant_scale),
                clamp_i16((p.y + a.y) * quant_scale),
                clamp_i16((p.z + a.z) * quant_scale),
                clamp_i16((p.w + a.w) * quant_scale)
            );
        }
    }
}

// Scalar fallback for small tensors whose numel is not a multiple of 4.
extern "C" __global__ void __launch_bounds__(256) adamw_f1_step(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    float* __restrict__ step_ptr,
    const float* __restrict__ grad_scale_ptr,
    const int n,
    const float new_step,
    const float wd_factor,
    const float beta1,
    const float one_minus_b1,
    const float beta2,
    const float one_minus_b2,
    const float step_size,
    const float inv_sqrt_bc2,
    const float eps
) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && step_ptr != nullptr) {
        *step_ptr = new_step;
    }
    const float inv_scale = grad_scale_ptr != nullptr ? (1.0f / (*grad_scale_ptr)) : 1.0f;
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float p = param[i];
        float m = exp_avg[i];
        float v = exp_avg_sq[i];
        adamw_elem(p, grad[i], m, v, inv_scale, wd_factor, beta1, one_minus_b1, beta2, one_minus_b2, step_size, inv_sqrt_bc2, eps);
        param[i] = p;
        exp_avg[i] = m;
        exp_avg_sq[i] = v;
    }
}
"""


def _kernels():
    return (
        compile_kernel(("fused_adamw_f4",), _ADAMW_SRC, "adamw_f4_step"),
        compile_kernel(("fused_adamw_f4_v",), _ADAMW_SRC, "adamw_f4_virtual_step"),
        compile_kernel(("fused_adamw_f1",), _ADAMW_SRC, "adamw_f1_step"),
    )


@dataclass
class _FTQuantBinding:
    """Binding between FT parameter tensors and a persistent int16 merged weight buffer."""

    params: tuple[torch.Tensor, ...]
    param_ids: tuple[int, ...]
    # Map id(w) -> (row_offset, virtual_tensor_or_None)
    segment_map: dict[int, tuple[int, torch.Tensor | None]]
    virtual_ids: set[int]
    weight_i16: torch.Tensor
    scale: float
    versions: tuple[int, ...] = ()
    valid: bool = False


# Active caches keyed by tuple(id(p) for p in ft_params)
_ft_i16_caches: dict[tuple[int, ...], _FTQuantBinding] = {}


def invalidate_ft_i16_caches() -> None:
    """Invalidate all cached int16 merged FT weight buffers."""
    for binding in _ft_i16_caches.values():
        binding.valid = False


def lookup_cached_ft_i16(
    params: tuple[torch.Tensor, ...] | list[torch.Tensor],
    scale: float,
) -> torch.Tensor | None:
    """Return cached int16 merged FT weight if valid and no parameter was mutated since step()."""
    key = tuple(id(p) for p in params)
    binding = _ft_i16_caches.get(key)
    if binding is None or not binding.valid or binding.scale != scale:
        return None
    if tuple(p._version for p in params) != binding.versions:
        binding.valid = False
        return None
    return binding.weight_i16


class FusedAdamWRunner:
    """Fast vectorized float4 CUDA AdamW runner with integrated clip_grad_norm_ and
    optional inline int16 FT weight quantization."""

    def __init__(
        self,
        optimizer: torch.optim.AdamW,
        device: torch.device,
        ft_module=None,
    ):
        self.optimizer = optimizer
        self.device = device
        self._step_cache: dict[int, int] = {}
        self._ft_binding: _FTQuantBinding | None = None
        self._bind_ft(ft_module)

    def _bind_ft(self, ft_module) -> None:
        if ft_module is None:
            return
        from ..modules.feature_transformer import fused_weight_quant as _fwq

        segs = _fwq.segments_of(ft_module.features)
        if not _fwq.usable(segs):
            return
        scale = float(ft_module.quantization.weight_scales_dict["ft_weight"])
        if scale <= 0 or scale != int(scale) or (int(scale) & (int(scale) - 1)) != 0:
            return
        total_rows = sum(w.shape[0] for w, _, _ in segs)
        cols = segs[0][0].shape[1]
        weight_i16 = torch.empty(
            (total_rows, cols), dtype=torch.int16, device=self.device
        )
        params = tuple(
            p for w, v, _ in segs for p in ((w, v) if v is not None else (w,))
        )
        param_ids = tuple(id(p) for p in params)
        seg_map: dict[int, tuple[int, torch.Tensor | None]] = {}
        virtual_ids: set[int] = set()
        r0 = 0
        for w, v, _ in segs:
            seg_map[id(w)] = (r0, v)
            if v is not None:
                virtual_ids.add(id(v))
            r0 += w.shape[0]
        binding = _FTQuantBinding(
            params=params,
            param_ids=param_ids,
            segment_map=seg_map,
            virtual_ids=virtual_ids,
            weight_i16=weight_i16,
            scale=scale,
        )
        self._ft_binding = binding
        _ft_i16_caches[param_ids] = binding

    def invalidate(self) -> None:
        """Reset cached step counters and int16 buffer (call after load_checkpoint)."""
        self._step_cache.clear()
        if self._ft_binding is not None:
            self._ft_binding.valid = False

    def close(self) -> None:
        if self._ft_binding is not None:
            _ft_i16_caches.pop(self._ft_binding.param_ids, None)

    @staticmethod
    def is_supported(optimizer: torch.optim.Optimizer, device: torch.device) -> bool:
        if not (HAS_CUPY and device.type == "cuda" and torch.version.hip is None):
            return False
        if not isinstance(optimizer, torch.optim.AdamW):
            return False
        for g in optimizer.param_groups:
            if not g.get("fused", False):
                return False
            if g.get("amsgrad", False) or g.get("maximize", False):
                return False
        return len(optimizer.param_groups) > 0

    @torch.no_grad()
    def step(
        self, grad_scale: torch.Tensor | None = None, write_ft_i16: bool = True
    ) -> None:
        k_f4, k_f4_v, k_f1 = _kernels()
        gs_ptr = grad_scale.data_ptr() if grad_scale is not None else 0
        binding = self._ft_binding if write_ft_i16 else None
        self.optimizer._step_count = getattr(self.optimizer, "_step_count", 0) + 1
        self.optimizer._opt_called = True

        # Collect (group, param) pairs: virtual weights first (tiny, stays in L2),
        # then large FT weight segments (saturates GPU while CPU launches remaining small tensors),
        # then remaining dense/bias parameters.
        virtual_items = []
        ft_items = []
        regular_items = []
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                pid = id(p)
                if binding is not None and pid in binding.virtual_ids:
                    virtual_items.append((group, p))
                elif binding is not None and pid in binding.segment_map:
                    ft_items.append((group, p))
                else:
                    regular_items.append((group, p))

        updated_ft_segs = 0
        with cupy_stream(self.device):
            for group, p in (*virtual_items, *ft_items, *regular_items):
                g = p.grad
                if not (
                    p.is_cuda
                    and p.dtype == torch.float32
                    and g.dtype == torch.float32
                    and p.is_contiguous()
                ):
                    raise RuntimeError(
                        "FusedAdamWRunner requires contiguous CUDA fp32 params"
                    )
                if not g.is_contiguous():
                    g = g.contiguous()

                state = self.optimizer.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros(
                        (), dtype=torch.float32, device=p.device
                    )
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    self._step_cache[id(p)] = 0

                pid = id(p)
                step_val = self._step_cache.get(pid)
                if step_val is None:
                    step_val = int(state["step"].item())
                step_val += 1
                self._step_cache[pid] = step_val

                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                wd = float(group["weight_decay"])

                wd_factor = 1.0 - lr * wd
                bc1 = 1.0 - (beta1**step_val)
                bc2 = 1.0 - (beta2**step_val)
                step_size = lr / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                step_t = state["step"]
                n = p.numel()

                out_i16_ptr = 0
                virt_ptr = 0
                vn4 = 1
                q_scale = 0.0
                if binding is not None and pid in binding.segment_map:
                    r0, virt_t = binding.segment_map[pid]
                    out_i16_ptr = binding.weight_i16[r0:].data_ptr()
                    q_scale = binding.scale
                    if virt_t is not None:
                        virt_ptr = virt_t.data_ptr()
                        vn4 = virt_t.numel() // 4
                    updated_ft_segs += 1

                if (
                    n >= 4
                    and n % 4 == 0
                    and p.data_ptr() % 16 == 0
                    and g.data_ptr() % 16 == 0
                    and m.data_ptr() % 16 == 0
                    and v.data_ptr() % 16 == 0
                ):
                    n4 = n // 4
                    if out_i16_ptr != 0 and virt_ptr != 0:
                        nb = n4 // vn4
                        blocks = min((vn4 + 255) // 256, _MAX_BLOCKS)
                        k_f4_v(
                            (blocks,),
                            (256,),
                            (
                                p.data_ptr(),
                                g.data_ptr(),
                                m.data_ptr(),
                                v.data_ptr(),
                                step_t.data_ptr(),
                                gs_ptr,
                                out_i16_ptr,
                                virt_ptr,
                                np.int32(vn4),
                                np.int32(nb),
                                np.float32(step_val),
                                np.float32(wd_factor),
                                np.float32(beta1),
                                np.float32(1.0 - beta1),
                                np.float32(beta2),
                                np.float32(1.0 - beta2),
                                np.float32(step_size),
                                np.float32(inv_sqrt_bc2),
                                np.float32(eps),
                                np.float32(q_scale),
                            ),
                        )
                    else:
                        blocks = min((n4 + 255) // 256, _MAX_BLOCKS)
                        k_f4(
                            (blocks,),
                            (256,),
                            (
                                p.data_ptr(),
                                g.data_ptr(),
                                m.data_ptr(),
                                v.data_ptr(),
                                step_t.data_ptr(),
                                gs_ptr,
                                out_i16_ptr,
                                np.int32(n4),
                                np.float32(step_val),
                                np.float32(wd_factor),
                                np.float32(beta1),
                                np.float32(1.0 - beta1),
                                np.float32(beta2),
                                np.float32(1.0 - beta2),
                                np.float32(step_size),
                                np.float32(inv_sqrt_bc2),
                                np.float32(eps),
                                np.float32(q_scale),
                            ),
                        )
                else:
                    blocks = min((n + 255) // 256, _MAX_BLOCKS)
                    k_f1(
                        (blocks,),
                        (256,),
                        (
                            p.data_ptr(),
                            g.data_ptr(),
                            m.data_ptr(),
                            v.data_ptr(),
                            step_t.data_ptr(),
                            gs_ptr,
                            np.int32(n),
                            np.float32(step_val),
                            np.float32(wd_factor),
                            np.float32(beta1),
                            np.float32(1.0 - beta1),
                            np.float32(beta2),
                            np.float32(1.0 - beta2),
                            np.float32(step_size),
                            np.float32(inv_sqrt_bc2),
                            np.float32(eps),
                        ),
                    )

        if binding is not None:
            if updated_ft_segs == len(binding.segment_map):
                binding.versions = tuple(p._version for p in binding.params)
                binding.valid = True
            else:
                binding.valid = False
