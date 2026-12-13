"""Fused merge + fake quantization of the FT weight against the QuantizationManager reference it
replaces (bit-identical, gradients included)."""

import numpy as np
import pytest
import torch

from model.cupy_utils import HAS_CUPY
from model.modules import ComposedFeatureTransformer, get_feature_cls
from model.modules.feature_transformer import fused_weight_quant as FWQ
from model.modules.features import InputFeature
from model.quantize import QuantizationConfig, QuantizationManager

needs_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_CUPY), reason="needs CUDA + CuPy"
)


def _ft(device, hier_factors=False):
    torch.manual_seed(0)
    ft = ComposedFeatureTransformer(
        get_feature_cls("Full_Threats+PP_3Wide+K32H3^"),
        64,
        QuantizationManager(QuantizationConfig()),
        hier_factors=hier_factors,
    ).to(device)
    with torch.no_grad():
        for f in ft.features:
            for table, _ in f.virtual_factors():
                table.normal_(std=0.01)
    return ft


@pytest.mark.parametrize("hier_factors", [False, True])
def test_merged_weight_follows_declared_factors(hier_factors):
    ft = _ft("cpu", hier_factors)
    assert [len(f.virtual_factors()) for f in ft.features] == (
        [3, 1, 3] if hier_factors else [0, 0, 1]
    )
    threats, k32h3 = ft.features[0], ft.features[-1]
    assert hier_factors or threats.merged_weight() is threats.weight
    merged = k32h3.weight + k32h3.virtual_weight.repeat(k32h3.NUM_BUCKETS, 1)
    if hier_factors:
        states, kings, planes = k32h3.GRID
        merged = merged.view(states, kings, planes, -1)
        merged = merged + k32h3.virtual_king_weight.view(1, kings, planes, -1)
        merged = merged + k32h3.virtual_block_weight.view(states, 1, planes, -1)
        merged = merged.view(k32h3.NUM_INPUTS, -1)
    assert torch.equal(k32h3.merged_weight(), merged)

    # the row maps the kernel takes describe the same merge
    for f in ft.features:
        merged = f.weight
        for table, row_map in f.virtual_factors():
            merged = merged + table[row_map.clamp(min=0)] * (row_map >= 0)[:, None]
        assert torch.equal(f.merged_weight(), merged)


@needs_cuda
@pytest.mark.parametrize("hier_factors", [False, True])
@pytest.mark.parametrize("fake_quantize_weights", [False, True])
def test_fused_weight_path_matches_quantization_manager(
    hier_factors, fake_quantize_weights
):
    ft = _ft("cuda", hier_factors)
    qm = ft.quantization
    params = list(ft.parameters())
    merged, bias = ft.merged_weight_and_bias(fake_quantize_weights)
    ref_merged = torch.cat([f.merged_weight() for f in ft.features])
    ref_bias = ft.bias
    if fake_quantize_weights:
        ref_merged = qm.fake_quantize_weights(ref_merged, "ft_weight")
        ref_bias = qm.fake_quantize_weights(ref_bias, "ft_bias")
    assert torch.equal(merged, ref_merged) and torch.equal(bias, ref_bias)
    g = torch.randn_like(merged)
    got = torch.autograd.grad(merged, params, g, allow_unused=True)
    want = torch.autograd.grad(ref_merged, params, g, allow_unused=True)
    for p, a, b in zip(params, got, want):
        if a is None or b is None:
            assert a is None and b is None
        elif any(p is f.weight for f in ft.features):
            assert torch.equal(a, b)
        else:  # a table's gradient is a sum over its rows, in any order
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)


class Rows(InputFeature):
    """A bare feature over the given weight."""

    def __init__(self, weight, grid=()):
        super().__init__()
        self.GRID = grid
        self.weight = torch.nn.Parameter(weight)


@needs_cuda
@pytest.mark.parametrize("cols", [1032, 520])
def test_merge_quant_matches_the_torch_chain(cols):
    gen = torch.Generator().manual_seed(cols)
    s = 254.0
    nb, nv = 32, 37
    w0 = torch.randn(301, cols, generator=gen) * 0.3
    w1 = torch.randn(nb * nv, cols, generator=gen) * 0.3
    # exact rounding ties
    w0[:7] = (torch.randint(-300, 300, (7, cols), generator=gen).float() + 0.5) / s
    w1[:5] = (torch.randint(-300, 300, (5, cols), generator=gen).float() + 0.5) / s
    # a table shared by the nb blocks of w1, and one that some rows of w1 take nothing from
    some_rows = torch.randint(-1, 11, (nb * nv,), generator=gen)
    f0, f1 = Rows(w0), Rows(w1, grid=(nb, nv))
    f1.add_factor("v", shape=(1, nv))
    f1.add_factor("u", row_map=some_rows)
    with torch.no_grad():
        f1.v.normal_(std=0.3, generator=gen)[:2] = 0.0
        f1.u.normal_(std=0.3, generator=gen)
    features = [f0.cuda(), f1.cuda()]
    assert FWQ.usable(features)
    some_rows = some_rows.cuda()
    u = f1.u[some_rows.clamp(min=0)] * (some_rows >= 0)[:, None]
    x = torch.cat([f0.weight, f1.weight + f1.v.repeat(nb, 1) + u])
    assert torch.equal(FWQ.merge_and_fake_quantize(features, s, False), x)
    ref = torch.round(x * s) * (np.float32(1.0) / np.float32(s)).item()
    assert torch.equal(FWQ.merge_and_fake_quantize(features, s), ref)


@needs_cuda
def test_weights_the_kernel_cannot_address_use_the_reference():
    """The kernel reads 16-byte-aligned float4s; anything else is left to the reference chain."""

    def feature(weight, tables=0):
        f = Rows(weight)
        for i in range(tables):
            f.add_factor(f"t{i}", row_map=torch.zeros(len(weight), dtype=torch.int32))
        return f.cuda()

    assert FWQ.usable([feature(torch.zeros(10, 8), FWQ.MAX_FACTORS)])
    assert not FWQ.usable([feature(torch.zeros(10, 8), FWQ.MAX_FACTORS + 1)])
    assert not FWQ.usable([feature(torch.zeros(10, 6))])
    offset = feature(torch.zeros(10, 8), 1)
    offset.t0 = torch.nn.Parameter(torch.zeros(9, device="cuda")[1:].view(1, 8))
    assert not FWQ.usable([offset])
    offset = feature(torch.zeros(10, 8))
    offset.weight = torch.nn.Parameter(torch.zeros(81, device="cuda")[1:].view(10, 8))
    assert not FWQ.usable([offset])
