import io

import torch

import model as M
from model.utils.serialize import CountingExporter, NNUEReader, NNUEWriter


def _roundtrip(ac0_mode: str, ac1_mode: str) -> None:
    cfg = M.NNUEConfig(
        features="Full_Threats+PP_3Wide+K32H3^",
        model_config=M.ModelConfig(
            L1=64,
            L2=16,
            L3=16,
            ac0_mode=ac0_mode,
            ac1_mode=ac1_mode,
            ls_keys="piececount",
            ls_factors="piececount",
            ft_hier_factors=True,
        ),
    )
    net = M.NNUE(cfg, max_epoch=1, num_batches_per_epoch=4)
    B = 4
    us = torch.ones(B, 1)
    them = torch.zeros(B, 1)
    wi = torch.tensor([[1, 60000, 65000, -1]] * B, dtype=torch.int32)
    bi = torch.tensor([[2, 60001, 65001, -1]] * B, dtype=torch.int32)
    ls = torch.zeros(B, dtype=torch.long)

    out = net.model(us, them, wi, bi, ls, True, True)
    assert out.shape == (B, 1)
    out.square().mean().backward()
    net.model.clip_weights(include_input=True)

    opts, _ = net.configure_optimizers()
    opt_params = {id(p) for g in opts[0].param_groups for p in g["params"]}
    for name, p in net.model.named_parameters():
        if p.requires_grad:
            assert id(p) in opt_params, f"Missing param in optimizer: {name}"

    writer = NNUEWriter(net.model, description="signed3")
    counting = CountingExporter()
    NNUEWriter(net.model, description="signed3", exporter=counting)
    assert len(writer.buf) == counting.size
    reader = NNUEReader(io.BytesIO(bytes(writer.buf)), cfg.features, cfg.model_config)
    writer2 = NNUEWriter(reader.model, description="signed3")
    assert writer.buf == writer2.buf


def test_signed3_ac0_and_ac1() -> None:
    _roundtrip("pair", "pair")
    _roundtrip("signed3", "pair")
    _roundtrip("signed3", "signed3")
