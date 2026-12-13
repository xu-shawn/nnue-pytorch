import math
from abc import ABC

import torch
from torch import nn


class InputFeature(nn.Module, ABC):
    NAME: str
    HASH: int
    NUM_INPUTS: int
    MAX_ACTIVE_FEATURES: int
    NUM_REAL_FEATURES: int
    EXPORT_WEIGHT_DTYPE: torch.dtype = torch.int16
    # The rows form NUM_BUCKETS consecutive blocks of NUM_INPUTS // NUM_BUCKETS rows (K32H3: one per
    # king bucket and state), and the active rows of one perspective all fall in a single block.
    NUM_BUCKETS: int = 1
    # The rows as a grid, for virtual weight tables that are broadcast over it (add_factor).
    GRID: tuple[int, ...] = ()

    def __init__(self):
        super().__init__()
        self._factors: list[tuple[str, tuple[int, ...] | None]] = []

    @property
    def FEATURE_NAME(self) -> str:
        return self.INPUT_FEATURE_NAME + ("^" if self._factors else "")

    def add_factor(
        self,
        name: str,
        *,
        shape: tuple[int, ...] | None = None,
        row_map: torch.Tensor | None = None,
    ) -> None:
        """Add the virtual weight table ``name``, shared between rows of the weight. Either the table
        is broadcast over the weight viewed as GRID, and ``shape`` is that view's shape with ones in
        the axes the table is shared along, or row r of the weight takes row ``row_map[r]`` of the
        table (none where that is negative). The tables only exist in training: coalesce() folds
        them into the weight."""
        if shape is not None:
            rows = torch.arange(math.prod(shape)).view(shape)
            row_map = rows.expand(self.GRID).reshape(-1)
        table = torch.zeros(int(row_map.max()) + 1, self.weight.shape[1])
        setattr(self, name, nn.Parameter(table))
        self.register_buffer(f"{name}_rows", row_map.to(torch.int32), persistent=False)
        self._factors.append((name, shape))

    def virtual_factors(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """(table, row_map) of every virtual weight table, as the fused merge kernel
        (fused_weight_quant) takes them."""
        return [
            (getattr(self, n), getattr(self, f"{n}_rows")) for n, _ in self._factors
        ]

    def _spread(self, name: str, shape: tuple[int, ...] | None):
        """(view, addend): the weight viewed as ``view`` takes ``addend`` from the table ``name``."""
        table = getattr(self, name)
        if shape is not None:
            return (*self.GRID, -1), table.view(*shape, -1)
        row_map = getattr(self, f"{name}_rows")
        rows = table[row_map.clamp(min=0)].mul_((row_map >= 0).unsqueeze(1))
        return rows.shape, rows

    def merged_weight(self) -> torch.Tensor:
        """Return effective weight matrix (with virtual weights merged if applicable)."""
        w = self.weight
        for factor in self._factors:
            view, addend = self._spread(*factor)
            w = (w.view(view) + addend).view_as(self.weight)
        return w

    def factor_grads(self, grad: torch.Tensor) -> list[torch.Tensor]:
        """The gradients of the virtual weight tables, given the gradient of merged_weight()."""
        grads = []
        for (_, shape), (table, row_map) in zip(self._factors, self.virtual_factors()):
            n = table.shape[0]
            if shape is not None:
                shared = [axis for axis, size in enumerate(shape) if size == 1]
                grads.append(grad.view(*self.GRID, -1).sum(shared).view(n, -1))
            else:
                # row n collects the rows that take nothing from the table
                index = torch.where(row_map < 0, n, row_map)
                rows = grad.new_zeros(n + 1, grad.shape[1]).index_add_(0, index, grad)
                grads.append(rows[:n])
        return grads

    @torch.no_grad()
    def coalesce(self) -> None:
        self.weight.copy_(self.merged_weight())
        self.zero_virtual_weights()

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        for table, _ in self.virtual_factors():
            table.zero_()

    @torch.no_grad()
    def init_weights(self) -> None:
        self.zero_virtual_weights()

    @torch.no_grad()
    def get_export_weights(self) -> torch.Tensor:
        return self.merged_weight().clone()

    @torch.no_grad()
    def load_export_weights(self, export_weight: torch.Tensor) -> None:
        self.weight.copy_(export_weight)
        self.zero_virtual_weights()

    @torch.no_grad()
    def clip_weights(self, quantization) -> None:
        """Clamp the effective weight to the export range by moving the weight; the tables stay."""
        min_w, max_w = quantization.get_ft_weight_bounds(self.EXPORT_WEIGHT_DTYPE)
        for factor in self._factors:
            view, addend = self._spread(*factor)
            self.weight.view(view).add_(addend)
        self.weight.clamp_(min_w, max_w)
        for factor in reversed(self._factors):
            view, addend = self._spread(*factor)
            self.weight.view(view).sub_(addend)

    def reset_parameters(self):
        sigma = math.sqrt(1 / self.NUM_INPUTS)
        with torch.no_grad():
            self.weight.uniform_(-sigma, sigma)
