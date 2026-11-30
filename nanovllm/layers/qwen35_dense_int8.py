"""Marlin W8A16 for large, real batches of Qwen3.5 attention projections."""

import torch
from torch import nn
from infer_opt.quant import Int8Linear
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    MARLIN_MAX_BLOCKS_PER_SM,
    apply_gptq_marlin_linear,
    marlin_make_workspace_new,
    marlin_pad_qweight,
    marlin_pad_scales,
    marlin_padded_nk,
    marlin_permute_scales,
)
from vllm.scalar_type import scalar_types

from nanovllm.utils.context import get_context


class MarlinAttentionLinear(nn.Module):
    def __init__(self, original, counts):
        super().__init__()
        self.original = original
        self.counts = counts
        n, k = original.weight.shape
        group = original.group_size
        if original.weight.dtype != torch.int8 or original.scale.dtype != torch.bfloat16 or group != 128:
            raise ValueError("Marlin attention requires INT8 weights and BF16 group-128 scales")
        # infer-opt stores signed bytes [N,K]. GPTQ packs four offset-binary
        # codes along K in each INT32 and passes [K/4,N] to Marlin's repacker.
        codes = original.weight.contiguous().view(torch.uint8).bitwise_xor(128)
        packed = codes.view(torch.int32).t().contiguous()
        pn, pk = marlin_padded_nk(n, k, group)
        packed = marlin_pad_qweight(packed, n, k, pn, pk)
        scales = marlin_pad_scales(original.scale.t().contiguous(), n, k, pn, pk, group)
        self.register_buffer("qweight", ops.gptq_marlin_repack(packed, pk, pn, 8), persistent=False)
        self.register_buffer("scales", marlin_permute_scales(scales, pk, pn, group), persistent=False)
        self.register_buffer("workspace", marlin_make_workspace_new(original.weight.device, MARLIN_MAX_BLOCKS_PER_SM),
                             persistent=False)

    def forward(self, x):
        rows = x.numel() // x.shape[-1]
        counts = self.counts["prefill" if get_context().is_prefill else "decode"]
        if rows <= 8:
            counts["original_calls"] += 1
            counts["original_rows"] += rows
            return self.original(x)
        counts["fused_calls"] += 1
        counts["fused_rows"] += rows
        out = apply_gptq_marlin_linear(x.contiguous(), self.qweight, self.scales, None, self.workspace,
                                      scalar_types.uint8b128, self.original.out_features, self.original.in_features)
        if self.original.bias is not None:
            out = out + self.original.bias.to(x.dtype)
        return out


class Qwen35AttentionProjections(nn.ModuleList):
    """Keep the original modules available to the independent reference model and small-row path."""

    def __init__(self, layers):
        super().__init__()
        self.counts = {
            phase: dict(fused_calls=0, original_calls=0, fused_rows=0, original_rows=0)
            for phase in ("prefill", "decode")
        }
        self.num_projections = 0
        for layer in layers:
            if layer.block_type == "linear_attention":
                attention = layer.linear_attn
                names = ("in_proj_qkv", "in_proj_z", "out_proj")
            else:
                attention = layer.self_attn
                names = ("q_proj", "k_proj", "v_proj", "o_proj")
            projections = nn.Module()
            for name in names:
                module = getattr(attention, name)
                if isinstance(module, Int8Linear) and module.group_size == 128:
                    module = MarlinAttentionLinear(module, self.counts)
                    self.num_projections += 1
                projections.add_module(name, module)
            self.append(projections)
        if not self.num_projections:
            raise ValueError("No group-128 INT8 attention projections found")

    def stats(self):
        return dict(backend="vllm-marlin-uint8b128", projections=self.num_projections,
                    group_size=128, min_rows=9,
                    prefill=self.counts["prefill"].copy(), decode=self.counts["decode"].copy())
