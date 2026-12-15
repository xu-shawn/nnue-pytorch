from collections.abc import Generator

import torch
from torch import nn

from ..quantize import QuantizationManager
from .config import LayerStacksConfig
from .stack_table import table_from_str
from .stacked_linear import FactorizedStackedLinear, StackedLinear

# Number of states of each layer-stack key (see LayerStacksConfig.ls_keys)
STACK_KEY_STATES = {"piececount": 8, "queen": 4, "pawnhalf": 3, "manyoffi": 2}


def stack_keys(ls_keys: str) -> list[str]:
    """The layer-stack keys (--ls-keys) in index order."""
    keys = [k for k in ls_keys.split(":") if k]
    for k in keys:
        assert k in STACK_KEY_STATES, (
            f"unknown layer-stack key {k!r} (known: {sorted(STACK_KEY_STATES)})"
        )
    assert len(set(keys)) == len(keys), f"repeated layer-stack key in {keys}"
    return keys


def stack_count(keys: list[str]) -> int:
    count = 1
    for k in keys:
        count *= STACK_KEY_STATES[k]
    return count


class LayerStacks(nn.Module):
    def __init__(
        self, count: int, config: LayerStacksConfig, quantization: QuantizationManager
    ):
        super().__init__()

        raw_count = count
        if config.ls_remap_table:
            remap = torch.tensor(table_from_str(config.ls_remap_table, raw_count))
            assert bool((remap[remap] == remap).all()), (
                "a fallback stack must not be remapped itself"
            )
        else:
            remap = torch.arange(raw_count)
        live = torch.nonzero(remap == torch.arange(raw_count)).flatten()
        stored = torch.full((raw_count,), -1, dtype=torch.long)
        stored[live] = torch.arange(len(live))
        count = len(live)

        self.raw_count = raw_count
        self.count = count
        self.L1 = config.L1
        self.L2 = config.L2
        self.L3 = config.L3
        self.ac0_mode = config.ac0_mode
        self.ac1_mode = config.ac1_mode
        valid_modes = ("pair", "signed3", "signed3_crossmul")
        assert self.ac0_mode in valid_modes, self.ac0_mode
        assert self.ac1_mode in valid_modes, self.ac1_mode
        mult_map = {"pair": 2, "signed3": 3, "signed3_crossmul": 4}
        self.ac0_mult = mult_map[self.ac0_mode]
        self.ac1_mult = mult_map[self.ac1_mode]
        self.gated_head = config.gated_head
        self.quantization = quantization

        # Factorizer only for the first layer because later
        # there's a non-linearity and factorization breaks.
        # This is by design. The weights in the further layers should be
        # able to diverge a lot.
        self.l1 = FactorizedStackedLinear(
            2 * self.L1 // 2, self.L2, raw_count, quantization, "ls_l1"
        )
        self.l2 = StackedLinear(
            self.L2 * self.ac0_mult, self.L3, raw_count, quantization, "ls_l2"
        )

        out_dims = 16 if self.gated_head else 1
        self.output = StackedLinear(
            self.L2 * self.ac0_mult + self.L3 * self.ac1_mult,
            out_dims,
            raw_count,
            quantization,
            "ls_output",
        )
        if count != raw_count:
            for layer in (self.l1, self.l2, self.output):
                layer.keep_first_stacks(count)

        with torch.no_grad():
            self.output.linear.bias.zero_()

        factors = [f for f in config.ls_factors.split(":") if f]
        if factors:
            maps = self.factor_maps(raw_count, factors, stack_keys(config.ls_keys))
            self.set_group_factors([m[live] for m in maps])

        self.register_buffer("stack_remap", stored[remap], persistent=False)
        self.register_buffer("stack_fallback", remap.clone())

    def _apply_hidden_act(
        self, x: torch.Tensor, mode: str, layer_idx: int, fake_quantize_acts: bool
    ) -> torch.Tensor:
        sqr = torch.pow(x, 2.0)
        if fake_quantize_acts:
            sqr = self.quantization.fake_quantize_ls_act(sqr)
        sqr = sqr * self.quantization.sqr_crelu_correction_factor
        pos = self.quantization.fake_quantize_ls_act(x) if fake_quantize_acts else x
        if mode in ("signed3", "signed3_crossmul"):
            neg = (
                self.quantization.fake_quantize_ls_act(-x)
                if fake_quantize_acts
                else -x
            )
            if mode == "signed3_crossmul":
                # Match Stockfish i32->i16 saturating narrow + saturating negation before mulhi_epi16.
                scale = (
                    self.quantization.hidden_quantized_one
                    * self.quantization.weight_scale_hidden[layer_idx]
                )
                x_i16 = torch.clamp(x, -32768.0 / scale, 32767.0 / scale)
                a = x_i16[:, 0::2]
                b = x_i16[:, 1::2]
                neg_a = torch.clamp(-a, max=32767.0 / scale)
                cross = torch.stack(
                    [torch.clamp(a * b, min=0.0), torch.clamp(b * neg_a, min=0.0)],
                    dim=2,
                ).reshape_as(x)
                if fake_quantize_acts:
                    cross = self.quantization.fake_quantize_ls_act(cross)
                cross = cross * self.quantization.sqr_crelu_correction_factor
                return self.quantization.clip_ls_act(
                    torch.cat([sqr, pos, neg, cross], dim=1)
                )
            return self.quantization.clip_ls_act(torch.cat([sqr, pos, neg], dim=1))
        return self.quantization.clip_ls_act(torch.cat([sqr, pos], dim=1))

    def forward(
        self,
        x: torch.Tensor,
        ls_indices: torch.Tensor,
        fake_quantize_acts: bool = True,
        fake_quantize_weights: bool = True,
    ):
        l1c_ = self.l1(x, ls_indices, fake_quantize_weights)

        # Extract the short-path skip connection before fake quantization
        l1x_out = l1c_[:, -2].view(-1, 1) - l1c_[:, -1].view(-1, 1)
        l1x_ = self._apply_hidden_act(l1c_, self.ac0_mode, 0, fake_quantize_acts)

        l2c_ = self.l2(l1x_, ls_indices, fake_quantize_weights)
        l2x_ = self._apply_hidden_act(l2c_, self.ac1_mode, 1, fake_quantize_acts)

        l3_input = torch.cat([l1x_, l2x_], dim=1)

        l3c_ = self.output(l3_input, ls_indices, fake_quantize_weights)
        if self.gated_head:
            v0 = l3c_[:, 0:1]
            v = l3c_[:, 1:8]
            g = l3c_[:, 9:16]
            if fake_quantize_acts:
                g = self.quantization.fake_quantize_ls_act(g)
            g = self.quantization.clip_ls_act(g)
            gated = (v * g).sum(dim=1, keepdim=True)
            if fake_quantize_acts:
                gated = self.quantization.fake_quantize_gated_sum(gated)
            l3c_ = v0 + gated

        if fake_quantize_acts:
            l1x_out = self.quantization.fake_quantize_skip_act(l1x_out)

        l3x_ = l3c_ + l1x_out
        if fake_quantize_acts:
            l3x_ = self.quantization.fake_quantize_output(l3x_)

        assert l3x_.shape[1] == 1, (
            f"Expected output shape (batch_size, 1), got {l3x_.shape}"
        )
        return l3x_

    @staticmethod
    def factor_maps(
        count: int, names: list[str], keys: list[str]
    ) -> list[torch.Tensor]:
        """Group id of every stack under each named factor: a key, or keys joined by '+' (e.g.
        "piececount+queen"). The stack index is the mixed-radix index of the keys."""
        assert count == stack_count(keys), (count, keys)
        rest = torch.arange(count)
        values = {}
        for k in reversed(keys):
            values[k] = rest % STACK_KEY_STATES[k]
            rest = rest // STACK_KEY_STATES[k]
        maps = []
        for name in names:
            group = torch.zeros(count, dtype=torch.long)
            for k in name.split("+"):
                assert k in values, (
                    f"layer-stack factor {name!r} uses {k!r}, not in --ls-keys {keys}"
                )
                group = group * STACK_KEY_STATES[k] + values[k]
            maps.append(group)
        return maps

    def set_group_factors(self, maps: list[torch.Tensor]) -> None:
        for layer in (self.l1, self.l2, self.output):
            layer.set_group_factors(maps)

    def group_factor_params(self, biases: bool) -> list:
        out = []
        for layer in (self.l1, self.l2, self.output):
            out += list(layer.group_factor_b if biases else layer.group_factor_w)
        return out

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        self.l1.zero_virtual_weights()

    @torch.no_grad()
    def get_coalesced_layer_stacks(
        self,
    ) -> Generator[tuple[nn.Linear, nn.Linear, nn.Linear], None, None]:
        # During training the buckets are represented by a single, wider, layer.
        # This representation needs to be transformed into individual layers
        # for the serializer, because the buckets are interpreted as separate layers.
        for j in range(self.count):
            yield self.l1.at_index(j), self.l2.at_index(j), self.output.at_index(j)

    @torch.no_grad()
    def coalesce_layer_stacks_inplace(self) -> None:
        self.l1.coalesce_weights()
        self.l2.coalesce_group_factors()
        self.output.coalesce_group_factors()
