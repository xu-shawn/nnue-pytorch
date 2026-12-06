"""Quantized int16 + L2-ordered fused double feature transformer (forward + backward).

When weight fake-quantization is enabled with a power-of-two scale (default 256) and
max activation <= 255/scale:
  1. Weights are merged and quantized straight into an int16 table (2x smaller than fp32).
  2. Forward runs one block per perspective in tile order (prep.order) for L2 cache locality
     on both perspectives, accumulates in exact int32, writes uint8 clamped values (4x smaller
     than fp32), and fuses activation fake-quantization directly into the l0_out store.
  3. Backward fuses the prologue directly into the tiled scatter using uint8 clamped values
     (eliminating grad_white/grad_black allocations and 536 MB/step of HBM traffic) and skips
     zero atomicAdds.

Registered as a torch.library.custom_op so torch.compile traces across it with zero graph breaks.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Sequence

import numpy as np
import torch
import torch.distributed as dist

from ...cupy_utils import HAS_CUPY, cupy_stream
from ...optimizers.fused_adamw_cuda import lookup_cached_ft_i16
from . import fused_weight_quant as _fwq
from . import tiled_ft_kernel as _tk
from .tiled_ft_prep import STATS, TiledPrep, claim_prep, prepare, warn_once

# Multi-GPU DDP overlap state (enabled by SimpleTrainer when FT weights are excluded from DDP buckets).
_ddp_overlap_enabled: bool = False
_ddp_overlap_stages: int = 1
_ft_allreduced_this_step: bool = False
_pending_ft_works: list = []


def set_ddp_overlap_enabled(enabled: bool, stages: int = 1) -> None:
    global _ddp_overlap_enabled, _ddp_overlap_stages
    _ddp_overlap_enabled = bool(enabled)
    _ddp_overlap_stages = int(stages)


def consume_ft_allreduced_flag() -> bool:
    global _ft_allreduced_this_step
    for w in _pending_ft_works:
        w.wait()
    _pending_ft_works.clear()
    val = _ft_allreduced_this_step
    _ft_allreduced_this_step = False
    return val


# Park (weakref(clamped_u8), TiledPrep, clamped_is_ordered) between forward and backward
# keyed by clamped_u8.data_ptr().
_bwd_prep: dict[int, tuple[weakref.ref, TiledPrep | None, bool]] = {}
_bwd_prep_lock = threading.Lock()


def _park_bwd_prep(
    clamped_u8: torch.Tensor, prep: TiledPrep | None, clamped_is_ordered: bool
) -> None:
    with _bwd_prep_lock:
        dead = [k for k, (ref, _, _) in _bwd_prep.items() if ref() is None]
        for k in dead:
            del _bwd_prep[k]
        _bwd_prep[clamped_u8.data_ptr()] = (
            weakref.ref(clamped_u8),
            prep,
            clamped_is_ordered,
        )


def _pop_bwd_prep(clamped_u8: torch.Tensor) -> tuple[TiledPrep | None, bool]:
    with _bwd_prep_lock:
        entry = _bwd_prep.pop(clamped_u8.data_ptr(), None)
    if entry is None:
        return None, False
    ref, prep, ordered = entry
    if ref() is None:
        return None, False
    return prep, ordered


def _is_power_of_two(x: float) -> bool:
    if x <= 0 or x != int(x):
        return False
    n = int(x)
    return (n & (n - 1)) == 0


def usable(
    segs,
    l1_size: int,
    num_inputs: int,
    scale: float,
    max_q_float: float,
    device: torch.device,
) -> bool:
    """Whether the quantized int16/uint8 ordered FT fast path supports this configuration."""
    if not (HAS_CUPY and torch.version.hip is None and device.type == "cuda"):
        return False
    if not _fwq.usable(segs):
        return False
    if not _is_power_of_two(scale):
        return False
    if max_q_float != int(max_q_float) or not (1 <= int(max_q_float) <= 255):
        return False
    if (
        l1_size < _tk.COLUMNS_PER_BLOCK
        or l1_size % _tk.COLUMNS_PER_BLOCK != 0
        or l1_size > 4096
        or num_inputs > (1 << _tk.ROW_BITS)
    ):
        return False
    return torch.cuda.get_device_capability(device)[0] >= 8


@torch.library.custom_op("nnue::quantized_double_ft_fwd", mutates_args=())
def quantized_double_ft_fwd(
    us: torch.Tensor,
    white_indices: torch.Tensor,
    black_indices: torch.Tensor,
    bias: torch.Tensor,
    params: Sequence[torch.Tensor],
    has_virtual: Sequence[bool],
    num_buckets: Sequence[int],
    scale: float,
    max_q: int,
    fake_quant_acts: bool,
    act_scale: float,
    act_eps: float,
    act_corr: float,
    need_clamped: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = us.device
    us_c = us.contiguous()
    w_idx = white_indices.contiguous()
    b_idx = black_indices.contiguous()
    batch_size, max_active = w_idx.shape
    l1_size = bias.shape[0]
    n_lists = 2 * batch_size

    layout = tuple(zip(has_virtual, num_buckets))
    weight_i16 = lookup_cached_ft_i16(params, scale)
    if weight_i16 is None:
        weight_i16 = _fwq.merge_and_quantize_i16_raw(params, layout, scale)
    bias_i32 = torch.round(bias * scale).to(torch.int32).contiguous()

    prep = claim_prep(white_indices)
    l0_out = torch.empty((batch_size, l1_size), dtype=torch.float32, device=dev)
    if need_clamped:
        clamped_u8 = torch.empty((n_lists, l1_size), dtype=torch.uint8, device=dev)
        _park_bwd_prep(clamped_u8, prep, prep is not None)
        clamped_ptr = clamped_u8.data_ptr()
    else:
        clamped_u8 = torch.empty((0, l1_size), dtype=torch.uint8, device=dev)
        clamped_ptr = 0

    order_ptr = prep.order.data_ptr() if prep is not None else 0
    inv_s = np.float32(1.0) / np.float32(scale)
    inv_s2 = np.float32(inv_s * inv_s)
    act_s = np.float32(act_scale)
    act_inv = np.float32(1.0) / act_s

    nthreads = _tk.forward_q16_ordered_threads(l1_size)
    if n_lists > 0:
        with cupy_stream(dev):
            _tk.forward_q16_ordered_kernel(max_active, l1_size, fake_quant_acts)(
                grid=(n_lists,),
                block=(nthreads,),
                args=(
                    us_c.data_ptr(),
                    w_idx.data_ptr(),
                    b_idx.data_ptr(),
                    order_ptr,
                    weight_i16.data_ptr(),
                    bias_i32.data_ptr(),
                    l0_out.data_ptr(),
                    clamped_ptr,
                    np.int32(batch_size),
                    np.int32(max_q),
                    inv_s2,
                    act_s,
                    np.float32(act_eps),
                    act_inv,
                    np.float32(act_corr),
                ),
            )
    return l0_out, clamped_u8


@quantized_double_ft_fwd.register_fake
def _quantized_double_ft_fwd_fake(
    us,
    white_indices,
    black_indices,
    bias,
    params,
    has_virtual,
    num_buckets,
    scale,
    max_q,
    fake_quant_acts,
    act_scale,
    act_eps,
    act_corr,
    need_clamped,
):
    batch_size = white_indices.shape[0]
    l1_size = bias.shape[0]
    l0_out = torch.empty((batch_size, l1_size), dtype=torch.float32, device=us.device)
    c_rows = 2 * batch_size if need_clamped else 0
    clamped_u8 = torch.empty((c_rows, l1_size), dtype=torch.uint8, device=us.device)
    return l0_out, clamped_u8


@torch.library.custom_op("nnue::quantized_double_ft_bwd", mutates_args=())
def quantized_double_ft_bwd(
    grad_l0: torch.Tensor,
    us: torch.Tensor,
    white_indices: torch.Tensor,
    black_indices: torch.Tensor,
    clamped_u8: torch.Tensor,
    total_rows: int,
    last_seg_rows: int,
    scale: float,
    max_q: int,
    act_corr: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _ft_allreduced_this_step
    dev = grad_l0.device
    if act_corr != 1.0:
        grad_l0 = grad_l0 * act_corr
    grad_l0 = grad_l0.contiguous()
    us_c = us.contiguous()
    batch_size, l1_size = grad_l0.shape

    prep, clamped_is_ordered = _pop_bwd_prep(clamped_u8)
    if prep is None:
        STATS["fallback"] += 1
        warn_once(
            "no_prefetch",
            "tiled FT backward: no preparation was prefetched for this batch, so it is built "
            "in the backward (one host sync per step). Training batches get it from the "
            "loader's prefetch hook (NNUE.prefetch_hook).",
        )
        prep = prepare(white_indices, black_indices)
        clamped_is_ordered = False
    if prep.n_lists != 2 * batch_size:
        raise RuntimeError("tiled backward: preparation does not match the batch")

    grad_ordered = torch.empty((prep.n_lists, l1_size), dtype=torch.float32, device=dev)
    grad_weight = torch.zeros(total_rows, l1_size, dtype=torch.float32, device=dev)
    grad_bias = torch.zeros(l1_size, dtype=torch.float32, device=dev)
    inv_scale = np.float32(1.0) / np.float32(scale)
    prologue_threads = _tk.forward_q16_ordered_threads(l1_size)

    do_ddp_overlap = (
        _ddp_overlap_enabled
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )

    if batch_size > 0:
        scatter_k = _tk.scatter_ordered_kernel(l1_size)
        scatter_grid = (prep.n_tiles, l1_size // _tk.COLUMNS_PER_BLOCK)
        scatter_block = (32 * _tk.WARPS_PER_BLOCK,)
        scatter_smem = _tk.scatter_ordered_shared_bytes()

        with cupy_stream(dev):
            _tk.prologue_u8_ordered_kernel(l1_size)(
                grid=(prep.n_lists,),
                block=(prologue_threads,),
                args=(
                    us_c.data_ptr(),
                    grad_l0.data_ptr(),
                    clamped_u8.data_ptr(),
                    prep.order.data_ptr(),
                    grad_ordered.data_ptr(),
                    np.int32(batch_size),
                    np.int32(max_q),
                    inv_scale,
                    np.int32(1 if clamped_is_ordered else 0),
                ),
            )

        if do_ddp_overlap and _ddp_overlap_stages >= 2 and total_rows >= 4096:
            # Multi-stage row-range scatter overlapped with zero-copy async NCCL AllReduce.
            # Run bucket-major tail (e.g. K32H3) first so NCCL starts immediately while the
            # remaining threat/piece segments scatter in parallel.
            stages: list[tuple[int, int, int]] = []
            if 0 < last_seg_rows < total_rows:
                r1 = total_rows - last_seg_rows
                if _ddp_overlap_stages >= 3 and last_seg_rows >= 2048:
                    r2 = r1 + last_seg_rows // 2
                    stages.extend(((r1, r2, 0), (r2, total_rows, 0)))
                else:
                    stages.append((r1, total_rows, 0))
                if _ddp_overlap_stages >= 4 and r1 >= 2048:
                    h1 = r1 // 2
                    stages.extend(((0, h1, 0), (h1, r1, 1)))
                else:
                    stages.append((0, r1, 1))
            else:
                r1 = total_rows // 2
                stages.extend(((0, r1, 0), (r1, total_rows, 1)))

            works = []
            for r_lo, r_hi, do_b in stages:
                with cupy_stream(dev):
                    scatter_k(
                        grid=scatter_grid,
                        block=scatter_block,
                        shared_mem=scatter_smem,
                        args=(
                            grad_ordered.data_ptr(),
                            prep.tile_start.data_ptr(),
                            prep.entries.data_ptr(),
                            grad_weight.data_ptr(),
                            grad_bias.data_ptr(),
                            np.int32(prep.n_lists),
                            np.uint32(r_lo),
                            np.uint32(r_hi),
                            np.int32(do_b),
                        ),
                    )
                works.append(
                    dist.all_reduce(
                        grad_weight[r_lo:r_hi], op=dist.ReduceOp.AVG, async_op=True
                    )
                )
            # Wait now for any K32H3 tail slices (needed by split_merged_grad virtual sum);
            # defer waiting on the final non-virtual slice until consume_ft_allreduced_flag()
            # so virtual-grad reduction overlaps with the final NCCL AllReduce.
            if 0 < last_seg_rows < total_rows:
                for w in works[:-1]:
                    w.wait()
                _pending_ft_works.append(works[-1])
            else:
                for w in works:
                    w.wait()
            _ft_allreduced_this_step = True
        else:
            with cupy_stream(dev):
                scatter_k(
                    grid=scatter_grid,
                    block=scatter_block,
                    shared_mem=scatter_smem,
                    args=(
                        grad_ordered.data_ptr(),
                        prep.tile_start.data_ptr(),
                        prep.entries.data_ptr(),
                        grad_weight.data_ptr(),
                        grad_bias.data_ptr(),
                        np.int32(prep.n_lists),
                        np.uint32(0),
                        np.uint32(0xFFFFFFFF),
                        np.int32(1),
                    ),
                )
            if do_ddp_overlap:
                dist.all_reduce(grad_weight, op=dist.ReduceOp.AVG)
                _ft_allreduced_this_step = True
    elif do_ddp_overlap:
        dist.all_reduce(grad_weight, op=dist.ReduceOp.AVG)
        _ft_allreduced_this_step = True

    return grad_bias, grad_weight


@quantized_double_ft_bwd.register_fake
def _quantized_double_ft_bwd_fake(
    grad_l0,
    us,
    white_indices,
    black_indices,
    clamped_u8,
    total_rows,
    last_seg_rows,
    scale,
    max_q,
    act_corr,
):
    l1_size = grad_l0.shape[1]
    grad_bias = torch.empty((l1_size,), dtype=torch.float32, device=grad_l0.device)
    grad_weight = torch.empty(
        (total_rows, l1_size), dtype=torch.float32, device=grad_l0.device
    )
    return grad_bias, grad_weight


def _setup_context(ctx, inputs, output):
    (
        us,
        white_indices,
        black_indices,
        _bias,
        params,
        has_virtual,
        num_buckets,
        scale,
        max_q,
        _fake_quant_acts,
        _act_scale,
        _act_eps,
        act_corr,
        _need_clamped,
    ) = inputs
    _l0_out, clamped_u8 = output
    layout = tuple(zip(has_virtual, num_buckets))
    ctx.save_for_backward(us, white_indices, black_indices, clamped_u8)
    ctx.layout = layout
    ctx.shapes = [p.shape for p in params]
    seg_rows = [params[i].shape[0] for i, _ in _fwq._iter_layout(layout)]
    ctx.total_rows = sum(seg_rows)
    ctx.last_seg_rows = seg_rows[-1] if (seg_rows and layout[-1][1] > 1) else 0
    ctx.scale = float(scale)
    ctx.max_q = int(max_q)
    ctx.act_corr = float(act_corr)


def _backward(ctx, grad_l0, _grad_clamped):
    us, white_indices, black_indices, clamped_u8 = ctx.saved_tensors
    grad_bias, grad_weight = quantized_double_ft_bwd(
        grad_l0,
        us,
        white_indices,
        black_indices,
        clamped_u8,
        ctx.total_rows,
        ctx.last_seg_rows,
        ctx.scale,
        ctx.max_q,
        ctx.act_corr,
    )
    grad_params = _fwq.split_merged_grad(grad_weight, ctx.layout, ctx.shapes)
    return (
        None,
        None,
        None,
        grad_bias,
        grad_params,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


quantized_double_ft_fwd.register_autograd(_backward, setup_context=_setup_context)


def forward_quantized_ft(
    us: torch.Tensor,
    white_indices: torch.Tensor,
    black_indices: torch.Tensor,
    bias: torch.Tensor,
    segs,
    scale: float,
    max_q: int,
    fake_quant_acts: bool,
    act_scale: float,
    act_eps: float,
    act_corr: float,
) -> torch.Tensor:
    has_virtual = [v is not None for _, v, _ in segs]
    num_buckets = [int(nb) for _, _, nb in segs]
    params = [p for w, v, _ in segs for p in ((w, v) if v is not None else (w,))]
    need_clamped = torch.is_grad_enabled() and any(
        p.requires_grad for p in (*params, bias)
    )
    l0_out, _ = quantized_double_ft_fwd(
        us,
        white_indices,
        black_indices,
        bias,
        params,
        has_virtual,
        num_buckets,
        float(scale),
        int(max_q),
        bool(fake_quant_acts),
        float(act_scale),
        float(act_eps),
        float(act_corr),
        bool(need_clamped),
    )
    return l0_out
