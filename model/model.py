import torch
from torch import nn

from .config import ModelConfig
from .modules import ComposedFeatureTransformer, LayerStacks, get_feature_cls
from .modules.layer_stacks import stack_count, stack_keys
from .quantize import QuantizationManager


class NNUEModel(nn.Module):
    def __init__(
        self,
        feature_name: str,
        config: ModelConfig,
    ):
        super().__init__()

        feature_cls = get_feature_cls(feature_name)
        self.L1 = config.L1
        self.L2 = config.L2
        self.L3 = config.L3

        self.quantize_config = config.quantize_config
        self.quantization = QuantizationManager(config.quantize_config)

        # The data loader computes the layer-stack index from these keys
        self.ls_keys = config.ls_keys

        self.input = ComposedFeatureTransformer(
            feature_cls,
            self.L1,
            self.quantization,
            hier_factors=config.ft_hier_factors,
        )
        self.feature_name = self.input.FEATURE_NAME
        self.input_feature_name = self.input.INPUT_FEATURE_NAME
        self.feature_hash = self.input.HASH
        self.layer_stacks = LayerStacks(
            stack_count(stack_keys(config.ls_keys)), config, self.quantization
        )
        self.num_ls_buckets = self.layer_stacks.count

        self.weight_clipping = self.quantization.generate_weight_clipping_config(self)

        self.input.init_weights()

    @torch.no_grad()
    def clip_weights(self, include_input):
        """
        Clips the weights of the model based on the min/max values allowed
        by the quantization scheme.
        """
        if include_input:
            self.input.clip_weights(self.quantization)

        for group in self.weight_clipping:
            for p in group["params"]:
                if "min_weight" in group or "max_weight" in group:
                    p_data_fp32 = p.data
                    min_weight = group["min_weight"]
                    max_weight = group["max_weight"]
                    has_v = "virtual_params" in group
                    stacked = group.get("stacked_layer")
                    has_g = stacked is not None and len(stacked.group_maps) > 0
                    if not has_v and not has_g:
                        p_data_fp32.clamp_(min_weight, max_weight)
                        continue
                    if (
                        min_weight is not None
                        and max_weight is not None
                        and stacked is not None
                        and p_data_fp32.is_cuda
                    ):
                        from .modules.feature_transformer.fused_weight_quant import (
                            clip_stacked_weight_fused,
                        )

                        vp_data = group["virtual_params"].data if has_v else None
                        g_ws = [fw.data for fw in stacked.group_factor_w] if has_g else []
                        g_ms = (
                            [
                                getattr(stacked, f"group_map_{f_idx}")
                                for f_idx in range(len(stacked.group_factor_w))
                            ]
                            if has_g
                            else []
                        )
                        if clip_stacked_weight_fused(
                            p_data_fp32,
                            vp_data,
                            g_ws,
                            g_ms,
                            stacked.count,
                            stacked.out_features,
                            min_weight,
                            max_weight,
                        ):
                            continue
                    # Fallback: add virtual + group offsets in place, clamp, then subtract back
                    # (matching K32H3.clip_weights) to avoid allocating multiple
                    # full-size (count*L2, L1) temporary tensors every step.
                    if has_v:
                        vp = group["virtual_params"].data
                        xs = p_data_fp32.shape[0] // vp.shape[0]
                        p_view = p_data_fp32.view(xs, vp.shape[0], vp.shape[1])
                        v_view = vp.view(1, vp.shape[0], vp.shape[1])
                        p_view.add_(v_view)
                    gw = None
                    if has_g:
                        out_f = stacked.out_features
                        in_f = stacked.in_features
                        for f_idx, fw in enumerate(stacked.group_factor_w):
                            m = getattr(stacked, f"group_map_{f_idx}").to(fw.device)
                            contrib = fw.data.view(-1, out_f, in_f)[m]
                            gw = contrib if gw is None else gw.add_(contrib)
                        p_data_fp32.view(stacked.count, out_f, in_f).add_(gw)
                    p_data_fp32.clamp_(min_weight, max_weight)
                    if gw is not None:
                        p_data_fp32.view(stacked.count, out_f, in_f).sub_(gw)
                    if has_v:
                        p_view.sub_(v_view)

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        self.input.zero_virtual_weights()
        self.layer_stacks.zero_virtual_weights()

    def forward_ft(
        self,
        us: torch.Tensor,
        them: torch.Tensor,
        white_indices: torch.Tensor,
        black_indices: torch.Tensor,
        fake_quantize_acts: bool,
        fake_quantize_weights: bool,
    ) -> torch.Tensor:
        return self.input(
            us,
            them,
            white_indices,
            black_indices,
            fake_quantize_acts,
            fake_quantize_weights,
        )

    def forward(
        self,
        us: torch.Tensor,
        them: torch.Tensor,
        white_indices: torch.Tensor,
        black_indices: torch.Tensor,
        layer_stack_indices: torch.Tensor,
        fake_quantize_acts: bool = True,
        fake_quantize_weights: bool = True,
    ):
        layer_stack_indices = self.layer_stacks.stack_remap[layer_stack_indices]

        l0_ = self.forward_ft(
            us,
            them,
            white_indices,
            black_indices,
            fake_quantize_acts,
            fake_quantize_weights,
        )
        x = self.layer_stacks(
            l0_, layer_stack_indices, fake_quantize_acts, fake_quantize_weights
        )

        return x
