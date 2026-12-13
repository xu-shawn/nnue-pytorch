import torch
from torch import nn

from .input_feature import InputFeature

_KNIGHT = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
_BISHOP = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
_ROOK = [(-1, 0), (1, 0), (0, -1), (0, 1)]
# Attacked piece types (0 pawn .. 4 queen) in index order, by attacker type.
_TARGETS = [(1, 3), (0, 1, 2, 3, 4), (0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3, 4)]


def _attacks(pt: int, color: int, sq: int) -> list[int]:
    """Squares a piece attacks from sq on an empty board, ascending."""
    if pt == 0:
        if not 8 <= sq < 56:
            return []
        steps, reach = [(-1, 1 - 2 * color), (1, 1 - 2 * color)], 1
    elif pt == 1:
        steps, reach = _KNIGHT, 1
    else:
        steps, reach = [_BISHOP, _ROOK, _BISHOP + _ROOK][pt - 2], 7
    f, r = sq & 7, sq >> 3
    return sorted(
        (r + dr * k) * 8 + f + df * k
        for df, dr in steps
        for k in range(1, reach + 1)
        if 0 <= f + df * k < 8 and 0 <= r + dr * k < 8
    )


def _factor_row_maps() -> dict[str, torch.Tensor]:
    """Row maps of the shared tables. A row is a threat (attacker, attacked piece, from, to) in the
    order of the loader's threat_index(); it shares a table row with the threats of the same two
    pieces and the same from square ("from"), to square ("to") or displacement ("rel"). Rows the
    loader never emits stay at -1."""
    maps = {name: [-1] * FullThreats.NUM_INPUTS for name in ("from", "to", "rel")}
    ids: dict[str, dict] = {name: {} for name in maps}
    row = 0
    for attacker in range(10):
        color, pt = divmod(attacker, 5)
        for attacked_color in range(2):
            for attacked_pt in _TARGETS[pt]:
                pieces = (attacker, attacked_color * 5 + attacked_pt)
                enemy = color != attacked_color
                for sq in range(64):
                    for to in _attacks(pt, color, sq):
                        # two pieces of one type attacking each other are a single input
                        if not (pt == attacked_pt and (enemy or pt != 0) and sq < to):
                            rel = ((to & 7) - (sq & 7), (to >> 3) - (sq >> 3))
                            for name, key in (("from", sq), ("to", to), ("rel", rel)):
                                maps[name][row] = ids[name].setdefault(
                                    (pieces, key), len(ids[name])
                                )
                        row += 1
    assert row == FullThreats.NUM_INPUTS
    return {name: torch.tensor(row_map) for name, row_map in maps.items()}


class FullThreats(InputFeature):
    HASH = 0x2C41EAEA
    FEATURE_NAME = "Full_Threats"
    INPUT_FEATURE_NAME = "Full_Threats"
    MAX_ACTIVE_FEATURES = 128

    NUM_INPUTS = 59808
    NUM_REAL_FEATURES = 59808
    EXPORT_WEIGHT_DTYPE = torch.int8

    def __init__(self, num_outputs: int, hier_factors: bool = False):
        super().__init__()

        self.num_outputs = num_outputs
        self.weight = nn.Parameter(
            torch.empty(self.NUM_INPUTS, num_outputs, dtype=torch.float32)
        )
        if hier_factors:
            for name, row_map in _factor_row_maps().items():
                self.add_factor(f"virtual_{name}_weight", row_map=row_map)

        self.reset_parameters()
