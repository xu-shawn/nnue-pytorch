import torch
from torch import nn

from .input_feature import InputFeature


def _file_invariant_rows() -> torch.Tensor:
    """Row map of the table shared by pawn pairs that differ only by a shift along the files. Rows of
    pairs more than one file apart are never active and stay at -1."""
    row_map = [-1] * PP3Wide.NUM_INPUTS
    ids: dict[tuple[int, int, int, int, int], int] = {}
    for hi in range(96):
        c1, sq1 = hi // 48, hi % 48 + 8
        for lo in range(hi):
            c2, sq2 = lo // 48, lo % 48 + 8
            df = (sq1 & 7) - (sq2 & 7)
            if abs(df) <= 1:
                key = (c1, c2, df, sq1 >> 3, sq2 >> 3)
                row_map[hi * (hi - 1) // 2 + lo] = ids.setdefault(key, len(ids))
    return torch.tensor(row_map)


class PP3Wide(InputFeature):
    HASH = 0x5C80FA69
    FEATURE_NAME = "PP_3Wide"
    INPUT_FEATURE_NAME = "PP_3Wide"
    MAX_ACTIVE_FEATURES = 100

    NUM_INPUTS = 4560
    NUM_REAL_FEATURES = 4560
    EXPORT_WEIGHT_DTYPE = torch.int8

    def __init__(self, num_outputs: int, hier_factors: bool = False):
        super().__init__()

        self.num_outputs = num_outputs
        self.weight = nn.Parameter(
            torch.empty(self.NUM_INPUTS, num_outputs, dtype=torch.float32)
        )
        if hier_factors:
            self.add_factor("virtual_fileinv_weight", row_map=_file_invariant_rows())

        self.reset_parameters()
