"""Build the starting model of the C4 fine-tune from a released .nnue.

Reads the .nnue into a model with flat (non-hierarchical) feature-transformer
factorizers, moves the shared part of the weights back into the virtual /
factorized tensors ("de-coalescing", the exported weights stay unchanged),
checks that re-serializing reproduces the input file byte for byte, and saves
a .pt for `train.py --resume-from-model`.

Usage (from the repository root):
    python scripts/c4_build_init.py nn-f12a5c2e781c.nnue f12a_decoal_flat.pt
"""

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FEATURES = "Full_Threats+PP_3Wide+K32H3^"

LS_KEYS = "piececount:queen:pawnhalf:manyoffi"

LS_FACTORS = "piececount+queen:pawnhalf:manyoffi"

LS_REMAP_OFFICIAL = (
    "1:0,3:2,6:8,7:11,9:8,12:14,13:14,15:14,17:16,18:22,19:22,20:22,21:22,23:22,"
    "28:26,34:32,40:38,46:44,52:50,58:56,64:62,70:68,76:74,77:75,80:81,82:78,83:81,"
    "86:87,88:84,89:87,94:92,95:93,98:96,100:96,101:99,104:105,106:102,107:105,"
    "110:111,112:108,113:111,116:117,118:114,119:117,120:121,122:123,124:123,125:123,"
    "126:127,128:129,130:129,131:129,132:133,134:135,136:135,137:135,138:139,140:141,"
    "142:141,143:141,144:145,146:145,147:145,148:145,149:145,150:151,152:151,153:151,"
    "154:151,155:151,156:157,158:157,159:157,160:157,161:157,162:163,164:163,165:163,"
    "166:163,167:163,168:169,170:169,171:169,172:169,173:169,174:175,176:175,177:175,"
    "178:175,179:175,180:181,182:181,183:181,184:181,185:181,186:187,188:187,189:187,"
    "190:187,191:187"
)


def _build_nnue_from_file(nnue_path: str, ft_hier_factors: bool = True):
    import model as M
    from model.config import ModelConfig

    cfg = M.NNUEConfig(
        features=FEATURES,
        model_config=ModelConfig(
            L1=1024,
            L2=32,
            L3=32,
            ls_keys=LS_KEYS,
            ls_factors=LS_FACTORS,
            ls_remap_table=LS_REMAP_OFFICIAL,
            ft_hier_factors=ft_hier_factors,
        ),
    )
    with open(nnue_path, "rb") as fh:
        reader = M.NNUEReader(fh, cfg.features, config=cfg.model_config)
    cfg.model_config.ls_remap_table = reader.config.ls_remap_table
    nnue = M.NNUE(config=cfg)
    nnue.model = reader.model
    return nnue, reader.description


def _decoalesce_inplace(nnue) -> dict[str, Any]:
    """Bit-exact de-coalescing of ALL feature virtual factorizers (K32H3 + FullThreats + PP3Wide when
    ft_hier_factors=True, or K32H3 global virtual when False) + LayerStacks factorized_linear + group_factors."""
    import torch

    stats: dict[str, Any] = {}
    with torch.no_grad():
        for f in nnue.model.input.features:
            fname = type(f).__name__
            orig_export = f.get_export_weights().clone()
            factors = f.virtual_factors()
            if factors:
                # Zero all virtual tables first
                for v, _ in factors:
                    v.data.zero_()
                w_res = f.weight.data  # (N, L1)
                n_rows = w_res.shape[0]
                # Active row mask: for K32H3 exclude king planes (plane >= 640); others use rmap >= 0
                if fname == "K32H3":
                    row_ok = (torch.arange(n_rows, device=w_res.device) % f.NUM_PLANES) < 640
                else:
                    row_ok = torch.ones(n_rows, dtype=torch.bool, device=w_res.device)
                tot_e = float((w_res[row_ok] ** 2).sum().item())

                for _it in range(3):
                    for v, rmap in factors:
                        rmap_d = rmap.to(w_res.device).long()
                        mask = row_ok & (rmap_d >= 0)
                        if not bool(mask.any()):
                            continue
                        idx = rmap_d[mask]
                        n_g = v.shape[0]
                        sums = torch.zeros((n_g, w_res.shape[1]), dtype=torch.float64, device=w_res.device)
                        cnts = torch.zeros(n_g, dtype=torch.float64, device=w_res.device)
                        sums.index_add_(0, idx, w_res[mask].to(torch.float64))
                        cnts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
                        means = (sums / cnts.clamp(min=1.0).unsqueeze(1)).to(w_res.dtype)
                        valid_g = (cnts > 0).unsqueeze(1)
                        means = means * valid_g.to(w_res.dtype)
                        v.data.add_(means)
                        w_res[mask] = w_res[mask] - means[idx]

                res_e = float((w_res[row_ok] ** 2).sum().item())
                new_export = f.get_export_weights()
                max_err = float((new_export - orig_export).abs().max().item())
                assert max_err < 1e-5, f"{fname} hier decoalesce error {max_err}"
                stats[f"{fname}_shared_energy_frac"] = round(1.0 - res_e / (tot_e + 1e-12), 4)
                stats[f"{fname}_max_err"] = max_err
            elif fname == "K32H3":
                W = f.weight.data.view(f.NUM_BUCKETS, f.NUM_PLANES, -1)
                tot_e = float((W[:, :640, :] ** 2).sum().item())
                virt_mean = W[:, :640, :].mean(dim=0)
                f.virtual_weight.data.zero_()
                f.virtual_weight.data[:640, :].copy_(virt_mean)
                W[:, :640, :].sub_(virt_mean.unsqueeze(0))
                res_e = float((W[:, :640, :] ** 2).sum().item())
                new_export = f.get_export_weights()
                max_err = float((new_export - orig_export).abs().max().item())
                assert max_err < 1e-6, f"K32H3 decoalesce error {max_err}"
                stats["K32H3_shared_energy_frac"] = round(1.0 - res_e / (tot_e + 1e-12), 4)
                stats["K32H3_max_err"] = max_err

        # LayerStacks de-coalescing
        ls = nnue.model.layer_stacks
        for lname, layer in [("l1", ls.l1), ("l2", ls.l2), ("output", ls.output)]:
            orig_w = torch.stack([layer.at_index(j).weight.data for j in range(ls.count)], dim=0)
            orig_b = torch.stack([layer.at_index(j).bias.data for j in range(ls.count)], dim=0)
            tot_lw = float((orig_w ** 2).sum().item())

            w_res = layer.linear.weight.data.view(ls.count, layer.out_features, layer.in_features)
            b_res = layer.linear.bias.data.view(ls.count, layer.out_features)

            if hasattr(layer, "factorized_linear"):
                mw = w_res.mean(dim=0)
                mb = b_res.mean(dim=0)
                layer.factorized_linear.weight.data.copy_(mw)
                layer.factorized_linear.bias.data.copy_(mb)
                w_res.sub_(mw.unsqueeze(0))
                b_res.sub_(mb.unsqueeze(0))

            for fw, fb in zip(layer.group_factor_w, layer.group_factor_b):
                fw.data.zero_()
                fb.data.zero_()
            for _it in range(3):
                for fw, fb, gmap in zip(layer.group_factor_w, layer.group_factor_b, layer.group_maps):
                    fw_v = fw.data.view(-1, layer.out_features, layer.in_features)
                    fb_v = fb.data.view(-1, layer.out_features)
                    for g in range(fw_v.shape[0]):
                        mask = gmap == g
                        if not bool(mask.any()):
                            continue
                        dw = w_res[mask].mean(dim=0)
                        db = b_res[mask].mean(dim=0)
                        fw_v[g].add_(dw)
                        fb_v[g].add_(db)
                        w_res[mask] -= dw.unsqueeze(0)
                        b_res[mask] -= db.unsqueeze(0)

            res_lw = float((w_res ** 2).sum().item())
            new_w = torch.stack([layer.at_index(j).weight.data for j in range(ls.count)], dim=0)
            new_b = torch.stack([layer.at_index(j).bias.data for j in range(ls.count)], dim=0)
            max_w_err = float((new_w - orig_w).abs().max().item())
            max_b_err = float((new_b - orig_b).abs().max().item())
            assert max_w_err < 1e-5 and max_b_err < 1e-5, f"{lname} err w={max_w_err} b={max_b_err}"
            stats[f"{lname}_shared_energy_frac"] = round(1.0 - res_lw / (tot_lw + 1e-12), 4)
            stats[f"{lname}_max_w_err"] = max_w_err

    return stats


def _verify_zero_diff_bytes(nnue, desc: str, ref_nnue_path: str) -> int:
    import numpy as np
    from model.utils.serialize import NNUEWriter

    cp = copy.deepcopy(nnue)
    cp.model.clip_weights(include_input=True)
    cp.model.input.coalesce()
    cp.model.layer_stacks.coalesce_layer_stacks_inplace()
    w = NNUEWriter(cp.model, desc, verbose=False)
    orig = Path(ref_nnue_path).read_bytes()
    assert len(w.buf) == len(orig), f"Len mismatch: {len(w.buf)} vs {len(orig)}"
    return int(np.sum(np.frombuffer(orig, dtype=np.uint8) != np.frombuffer(w.buf, dtype=np.uint8)))


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nnue", help="input .nnue (e.g. nn-f12a5c2e781c.nnue)")
    p.add_argument("out", help="output .pt")
    p.add_argument("--ft-hier-factors", action="store_true", help="build with hierarchical FT factorizers (the C4 run used flat)")
    args = p.parse_args()

    nnue, desc = _build_nnue_from_file(args.nnue, ft_hier_factors=args.ft_hier_factors)
    stats = _decoalesce_inplace(nnue)
    diff_b = _verify_zero_diff_bytes(nnue, desc, args.nnue)
    assert diff_b == 0, f"re-serialized net differs from input by {diff_b} bytes"
    torch.save(nnue, args.out)
    print(f"saved {args.out} | diff_bytes={diff_b} | stats={stats}")


if __name__ == "__main__":
    main()
