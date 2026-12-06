"""Parity and regression tests for CUDA training optimizations:
- Quantized int16/uint8 L2-ordered feature transformer (quantized_ft)
- Planned bucket-contiguous LayerStacks (grouped_linear_cuda)
- Fused stacked weight clipping (clip_stacked_weights)
- Vectorized FusedAdamWRunner with inline int16 FT weight quantization
"""

from __future__ import annotations

import warnings

import pytest
import torch

from model.config import ModelConfig, NNUEConfig
from model.cupy_utils import HAS_CUPY
from model.model import NNUEModel
from model.modules.config import LayerStacksConfig
from model.modules.feature_transformer import (
    fused_weight_quant as _fwq,
    quantized_ft as _qft,
)
from model.modules.feature_transformer.composed_feature_transformer import (
    ComposedFeatureTransformer,
)
from model.modules.feature_transformer.tiled_ft_prep import register_prep
from model.modules.features import get_feature_cls
from model.modules.layer_stacks import LayerStacks
from model.nnue import NNUE
from model.optimizers.config import OptimizerConfig
from model.optimizers.fused_adamw_cuda import (
    FusedAdamWRunner,
    invalidate_ft_i16_caches,
    lookup_cached_ft_i16,
)
from model.quantize import QuantizationConfig, QuantizationManager


def _ampere_cupy_available() -> bool:
    return (
        torch.cuda.is_available()
        and HAS_CUPY
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] >= 8
    )


_SKIP_REASON = "requires NVIDIA Ampere+ GPU with CuPy"


def _random_indices(
    batch_size: int, max_active: int, num_inputs: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    w_idx = torch.randint(
        0, num_inputs, (batch_size, max_active), dtype=torch.int32, device=device
    )
    b_idx = torch.randint(
        0, num_inputs, (batch_size, max_active), dtype=torch.int32, device=device
    )
    for row in range(batch_size):
        nw = 1 + ((row * 17 + 5) % (max_active - 1))
        nb = 1 + ((row * 23 + 3) % (max_active - 1))
        w_idx[row, nw:] = -1
        b_idx[row, nb:] = -1
    return w_idx, b_idx


@pytest.mark.skipif(not _ampere_cupy_available(), reason=_SKIP_REASON)
@pytest.mark.parametrize("fake_quant_acts", [True, False])
@pytest.mark.parametrize("use_prefetched_prep", [True, False])
def test_quantized_ft_fwd_bwd_parity(fake_quant_acts, use_prefetched_prep):
    device = torch.device("cuda")
    torch.manual_seed(42)
    feature_cls = get_feature_cls("PP_3Wide+K32H3^")
    l1 = 128
    batch_size = 64
    max_active = 32
    qm = QuantizationManager(QuantizationConfig())

    ft = ComposedFeatureTransformer(feature_cls, l1, qm).to(device)
    with torch.no_grad():
        for p in ft.parameters():
            p.copy_(torch.randn_like(p) * 0.05)

    us = torch.randint(0, 2, (batch_size, 1), device=device).float()
    them = 1.0 - us
    w_idx, b_idx = _random_indices(batch_size, max_active, ft.NUM_INPUTS, device)
    grad_out = torch.randn((batch_size, l1), device=device)

    # Fast quantized_ft path
    if use_prefetched_prep:
        register_prep(w_idx, b_idx, ft.list_buckets())
    out_fast = ft(us, them, w_idx, b_idx, fake_quant_acts, True)
    (out_fast * grad_out).sum().backward()
    grads_fast = [p.grad.clone() for p in ft.parameters()]

    # Reference path (disable quantized_ft)
    for p in ft.parameters():
        p.grad = None
    orig_usable = _qft.usable
    try:
        _qft.usable = lambda *a, **kw: False
        out_ref = ft(us, them, w_idx, b_idx, fake_quant_acts, True)
        (out_ref * grad_out).sum().backward()
        grads_ref = [p.grad.clone() for p in ft.parameters()]
    finally:
        _qft.usable = orig_usable

    assert torch.equal(out_fast, out_ref)
    for gf, gr in zip(grads_fast, grads_ref):
        torch.testing.assert_close(gf, gr, atol=1e-4, rtol=1e-3)


@pytest.mark.skipif(not _ampere_cupy_available(), reason=_SKIP_REASON)
@pytest.mark.parametrize("batch_size", [37, 1024])
def test_grouped_linear_planned_parity(batch_size):
    device = torch.device("cuda")
    torch.manual_seed(123)
    count = 32
    layer = LayerStacks(
        count,
        LayerStacksConfig(L1=1024, L2=32, L3=32, ls_factors=""),
        QuantizationManager(QuantizationConfig()),
    ).to(device)
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.randn_like(p) * 0.25)

    x_base = (torch.randint(0, 128, (batch_size, 1024), device=device) / 128.0).float()
    # Leave some buckets intentionally empty.
    ls_indices = torch.randint(0, count - 4, (batch_size,), device=device)
    grad_out = torch.randn((batch_size, 1), device=device)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        # Reference IEEE path
        torch.backends.cuda.matmul.allow_tf32 = False
        x_ref = x_base.clone().requires_grad_(True)
        y_ref = layer(x_ref, ls_indices, True, True)
        (y_ref * grad_out).sum().backward()
        dx_ref = x_ref.grad.clone()
        grads_ref = [p.grad.clone() for p in layer.parameters()]

        # Planned CUDA TF32 path
        for p in layer.parameters():
            p.grad = None
        torch.backends.cuda.matmul.allow_tf32 = True
        x_fast = x_base.clone().requires_grad_(True)
        y_fast = layer(x_fast, ls_indices, True, True)
        (y_fast * grad_out).sum().backward()
        dx_fast = x_fast.grad.clone()
        grads_fast = [p.grad.clone() for p in layer.parameters()]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    assert torch.equal(y_fast, y_ref)
    torch.testing.assert_close(dx_fast, dx_ref, atol=5e-3, rtol=5e-3)
    for gf, gr in zip(grads_fast, grads_ref):
        torch.testing.assert_close(gf, gr, atol=5e-3, rtol=5e-3)


@pytest.mark.skipif(not _ampere_cupy_available(), reason=_SKIP_REASON)
def test_fused_clip_stacked_weights_parity_and_cache_invalidation():
    import model.model as _model_mod

    device = torch.device("cuda")
    torch.manual_seed(7)
    cfg = ModelConfig(
        L1=128,
        L2=16,
        L3=16,
        ls_keys="piececount:queen",
        ls_factors="piececount+queen",
    )

    m_fast = NNUEModel("PP_3Wide+K32H3^", cfg).to(device)
    m_ref = NNUEModel("PP_3Wide+K32H3^", cfg).to(device)
    with torch.no_grad():
        for pf, pr in zip(m_fast.parameters(), m_ref.parameters()):
            v = torch.randn_like(pf) * 2.5
            pf.copy_(v)
            pr.copy_(v)

    m_fast.clip_weights(include_input=False)
    orig_clip = _model_mod._clip_stacked_cuda
    try:
        _model_mod._clip_stacked_cuda = lambda *a, **kw: False
        m_ref.clip_weights(include_input=False)
    finally:
        _model_mod._clip_stacked_cuda = orig_clip

    for pf, pr in zip(m_fast.parameters(), m_ref.parameters()):
        assert torch.equal(pf, pr)

    # Verify clip_weights(include_input=True) invalidates inline int16 FT cache.
    nnue = NNUE(
        NNUEConfig(
            features="PP_3Wide+K32H3^",
            model_config=cfg,
            optimizer_config=OptimizerConfig(optimizer_name="adamw", lr=1e-3),
        )
    ).to(device)
    opts, _ = nnue.configure_optimizers()
    opt = opts[0]
    runner = FusedAdamWRunner(opt, device, ft_module=nnue.model.input)
    for p in nnue.parameters():
        p.grad = torch.randn_like(p) * 0.01
    runner.step(write_ft_i16=True)

    segs = _fwq.segments_of(nnue.model.input.features)
    ft_params = [p for w, v, _ in segs for p in ((w, v) if v is not None else (w,))]
    q_scale = float(nnue.model.input.quantization.weight_scales_dict["ft_weight"])
    assert lookup_cached_ft_i16(ft_params, q_scale) is not None
    nnue.model.clip_weights(include_input=True)
    assert lookup_cached_ft_i16(ft_params, q_scale) is None


@pytest.mark.skipif(not _ampere_cupy_available(), reason=_SKIP_REASON)
def test_fused_adamw_runner_parity():
    device = torch.device("cuda")
    torch.manual_seed(99)
    cfg = ModelConfig(L1=128, L2=16, L3=16, ls_keys="piececount", ls_factors="")
    nnue_cfg = NNUEConfig(
        features="PP_3Wide+K32H3^",
        model_config=cfg,
        optimizer_config=OptimizerConfig(
            optimizer_name="adamw",
            lr=1e-3,
            ft_weight_decay=0.02,
            virtual_ft_weight_decay=0.02,
            dense_weight_decay=0.0,
            factorized_weight_decay=4e-5,
            one_cycle_steps=100,
        ),
    )

    m_fast = NNUE(nnue_cfg).to(device)
    m_ref = NNUE(nnue_cfg).to(device)
    m_ref.load_state_dict(m_fast.state_dict())

    opts_fast, schs_fast = m_fast.configure_optimizers()
    opts_ref, schs_ref = m_ref.configure_optimizers()
    opt_fast, sch_fast = opts_fast[0], schs_fast[0]["scheduler"]
    opt_ref, sch_ref = opts_ref[0], schs_ref[0]["scheduler"]

    invalidate_ft_i16_caches()
    runner = FusedAdamWRunner(opt_fast, device, ft_module=m_fast.model.input)
    clip_val = 2.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(5):
            grads = [torch.randn_like(p) * 0.1 for p in m_fast.parameters()]
            for pf, pr, g in zip(m_fast.parameters(), m_ref.parameters(), grads):
                pf.grad = g.clone()
                pr.grad = g.clone()

            # Fast path
            norms = torch._foreach_norm([p.grad for p in m_fast.parameters()], 2.0)
            total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
            grad_scale = ((total_norm + 1e-6) / clip_val).clamp_(min=1.0)
            runner.step(grad_scale=grad_scale, write_ft_i16=True)
            sch_fast.step()

            # Reference PyTorch path
            torch.nn.utils.clip_grad_norm_(m_ref.parameters(), clip_val)
            opt_ref.step()
            sch_ref.step()

    lr_warnings = [w for w in caught if "lr_scheduler.step()" in str(w.message)]
    assert not lr_warnings, f"Unexpected lr_scheduler warnings: {lr_warnings}"

    for pf, pr in zip(m_fast.parameters(), m_ref.parameters()):
        torch.testing.assert_close(pf, pr, atol=1e-5, rtol=1e-4)

    # Inline int16 cache must be bit-identical to freshly merged & quantized weights.
    segs = _fwq.segments_of(m_fast.model.input.features)
    ft_params = [p for w, v, _ in segs for p in ((w, v) if v is not None else (w,))]
    layout = tuple((v is not None, int(nb)) for _, v, nb in segs)
    q_scale = float(m_fast.model.input.quantization.weight_scales_dict["ft_weight"])
    cached_i16 = lookup_cached_ft_i16(ft_params, q_scale)
    assert cached_i16 is not None
    expected_i16 = _fwq.merge_and_quantize_i16_raw(ft_params, layout, q_scale)
    assert torch.equal(cached_i16, expected_i16)
