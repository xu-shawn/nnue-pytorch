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
    from model.utils.factor_layout import decoalesce_inplace

    return decoalesce_inplace(nnue)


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
