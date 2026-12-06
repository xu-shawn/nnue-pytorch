import numpy as np
import torch
from torch import nn

from .config import ModelConfig
from .cupy_utils import HAS_CUPY, compile_kernel, cupy_stream
from .modules import ComposedFeatureTransformer, LayerStacks, get_feature_cls
from .modules.layer_stacks import stack_count, stack_keys
from .quantize import QuantizationManager

_CLIP_STACKED_SRC = r"""
typedef long long int64_t;

extern "C" __global__ void clip_stacked_weights(
    float* __restrict__ p,
    const float* __restrict__ virt,
    const float* __restrict__ gw0, const int64_t* __restrict__ gm0,
    const float* __restrict__ gw1, const int64_t* __restrict__ gm1,
    const float* __restrict__ gw2, const int64_t* __restrict__ gm2,
    const float* __restrict__ gw3, const int64_t* __restrict__ gm3,
    const int n_groups,
    const int count,
    const int out_f,
    const int in_f,
    const float min_w,
    const float max_w
) {
    const int64_t total = (int64_t)count * out_f * in_f;
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    const int64_t stack_stride = (int64_t)out_f * in_f;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int stack = (int)(idx / stack_stride);
        const int rem = (int)(idx - (int64_t)stack * stack_stride);
        const int o = rem / in_f;
        const int col = rem - o * in_f;
        float lo = min_w;
        float hi = max_w;
        if (virt != nullptr) {
            const float v = virt[(int64_t)o * in_f + col];
            lo -= v;
            hi -= v;
        }
        if (n_groups > 0) {
            float gw = gw0[((int64_t)gm0[stack] * out_f + o) * in_f + col];
            if (n_groups >= 2) gw += gw1[((int64_t)gm1[stack] * out_f + o) * in_f + col];
            if (n_groups >= 3) gw += gw2[((int64_t)gm2[stack] * out_f + o) * in_f + col];
            if (n_groups >= 4) gw += gw3[((int64_t)gm3[stack] * out_f + o) * in_f + col];
            lo -= gw;
            hi -= gw;
        }
        float val = p[idx];
        if (val < lo) val = lo;
        else if (val > hi) val = hi;
        p[idx] = val;
    }
}
"""


def _clip_stacked_cuda(p, min_w, max_w, virtual_params, stacked_layer) -> bool:
    if not (
        HAS_CUPY
        and p.is_cuda
        and p.dtype == torch.float32
        and p.is_contiguous()
        and min_w is not None
        and max_w is not None
    ):
        return False
    if virtual_params is not None and not (
        virtual_params.is_cuda
        and virtual_params.dtype == torch.float32
        and virtual_params.is_contiguous()
    ):
        return False
    gw_ptrs = [0, 0, 0, 0]
    gm_ptrs = [0, 0, 0, 0]
    n_groups = 0
    count = 1
    out_f = p.shape[0]
    in_f = p.shape[1]
    if stacked_layer is not None:
        count = stacked_layer.count
        out_f = stacked_layer.out_features
        in_f = stacked_layer.in_features
        n_groups = len(stacked_layer.group_maps)
        if n_groups > 4:
            return False
        for f in range(n_groups):
            fw = stacked_layer.group_factor_w[f].data
            gm = getattr(stacked_layer, f"group_map_{f}")
            if not (
                fw.is_cuda
                and fw.dtype == torch.float32
                and fw.is_contiguous()
                and gm.is_cuda
                and gm.dtype == torch.int64
                and gm.is_contiguous()
            ):
                return False
            gw_ptrs[f] = fw.data_ptr()
            gm_ptrs[f] = gm.data_ptr()
    elif virtual_params is not None:
        out_f = virtual_params.shape[0]
        count = p.shape[0] // out_f
        in_f = virtual_params.shape[1]

    if p.numel() == 0:
        return True
    blocks = min((p.numel() + 255) // 256, 4096)
    with cupy_stream(p.device):
        kernel = compile_kernel(
            ("clip_stacked_weights",), _CLIP_STACKED_SRC, "clip_stacked_weights"
        )
        kernel(
            (blocks,),
            (256,),
            (
                p.data_ptr(),
                0 if virtual_params is None else virtual_params.data.data_ptr(),
                gw_ptrs[0],
                gm_ptrs[0],
                gw_ptrs[1],
                gm_ptrs[1],
                gw_ptrs[2],
                gm_ptrs[2],
                gw_ptrs[3],
                gm_ptrs[3],
                np.int32(n_groups),
                np.int32(count),
                np.int32(out_f),
                np.int32(in_f),
                np.float32(min_w),
                np.float32(max_w),
            ),
        )
    return True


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

        self.input = ComposedFeatureTransformer(feature_cls, self.L1, self.quantization)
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
            from .optimizers.fused_adamw_cuda import invalidate_ft_i16_caches

            invalidate_ft_i16_caches()

        for group in self.weight_clipping:
            for p in group["params"]:
                if "min_weight" in group or "max_weight" in group:
                    p_data_fp32 = p.data
                    min_weight = group["min_weight"]
                    max_weight = group["max_weight"]
                    if _clip_stacked_cuda(
                        p_data_fp32,
                        min_weight,
                        max_weight,
                        group.get("virtual_params"),
                        group.get("stacked_layer"),
                    ):
                        continue
                    if "virtual_params" in group:
                        virtual_params = group["virtual_params"]
                        xs = p_data_fp32.shape[0] // virtual_params.shape[0]
                        ys = p_data_fp32.shape[1] // virtual_params.shape[1]
                        expanded_virtual_layer = virtual_params.repeat(xs, ys)
                        if min_weight is not None:
                            min_weight = (
                                p_data_fp32.new_full(p_data_fp32.shape, min_weight)
                                - expanded_virtual_layer
                            )
                        if max_weight is not None:
                            max_weight = (
                                p_data_fp32.new_full(p_data_fp32.shape, max_weight)
                                - expanded_virtual_layer
                            )
                    if "stacked_layer" in group:
                        ge = group["stacked_layer"].group_expansion()
                        if ge is not None:
                            gw = ge[0].detach()
                            if not torch.is_tensor(min_weight):
                                min_weight = p_data_fp32.new_full(
                                    p_data_fp32.shape, min_weight
                                )
                            if not torch.is_tensor(max_weight):
                                max_weight = p_data_fp32.new_full(
                                    p_data_fp32.shape, max_weight
                                )
                            min_weight = min_weight - gw
                            max_weight = max_weight - gw
                    p_data_fp32.clamp_(min_weight, max_weight)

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
