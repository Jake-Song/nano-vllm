"""Qwen3.5 dense and MoE text generation with paged attention and per-request delta states."""

from itertools import accumulate
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from nanovllm.layers.attention import Attention
from nanovllm.layers.indexed_delta import decode_delta
from nanovllm.utils.context import get_context


def _paged_attention(layer, paged, hidden, rope, projections):
    from infer_opt.qwen3_5 import apply_rotary_pos_emb

    n, dim = hidden.shape[0], layer.head_dim
    q, gate = projections.q_proj(hidden).view(n, -1, 2 * dim).chunk(2, -1)
    q = layer.q_norm(q)
    k = layer.k_norm(projections.k_proj(hidden).view(n, -1, dim))
    v = projections.v_proj(hidden).view(n, -1, dim)
    cos, sin = rope
    q, k = apply_rotary_pos_emb(q, k, cos.squeeze(0), sin.squeeze(0), unsqueeze_dim=1)
    out = paged(q, k, v).reshape(n, -1)
    return projections.o_proj(out * gate.reshape(n, -1).sigmoid())


def _initial_state(pool, slots, reset_mask):
    states = pool.index_select(0, slots)
    mask_shape = (slots.numel(),) + (1,) * (states.ndim - 1)
    return states.masked_fill_(reset_mask.view(mask_shape), 0)


def _delta_attention(layer, hidden, conv_states, recurrent_states, slots, cpu_cu_seqlens, projections):
    from fla.modules.causal_conv1d import causal_conv1d, causal_conv1d_update
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    context = get_context()
    n = hidden.shape[0]
    mixed = projections.in_proj_qkv(hidden)
    z = projections.in_proj_z(hidden)
    beta = layer.in_proj_b(hidden).sigmoid()
    g = -layer.A_log.float().exp() * F.softplus(layer.in_proj_a(hidden).float() + layer.dt_bias)
    weight = layer.conv1d.weight.squeeze(1)
    if context.is_prefill:
        # With no prefix KV blocks, every row is starting at position zero.
        # A mixed batch can include both fresh requests and continued chunks.
        initial = None
        if context.block_tables is not None:
            initial = _initial_state(conv_states, slots, context.state_reset_mask)
        mixed, final_conv = causal_conv1d(
            mixed.unsqueeze(0), weight, initial_state=initial, output_final_state=True,
            cu_seqlens=context.cu_seqlens_q, cu_seqlens_cpu=cpu_cu_seqlens,
        )
    else:
        local_conv = conv_states.index_select(0, slots)
        mixed, final_conv = causal_conv1d_update(mixed, local_conv, weight=weight)
    conv_states.index_copy_(0, slots, final_conv)

    mixed = F.silu(mixed).view(n, -1)
    q, k, v = mixed.split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
    q = q.reshape(n, layer.num_k_heads, layer.head_k_dim)
    k = k.reshape_as(q)
    v = v.reshape(n, layer.num_v_heads, layer.head_v_dim)
    if context.is_prefill:
        initial = None
        if context.block_tables is not None:
            initial = _initial_state(recurrent_states, slots, context.state_reset_mask)
        out, final_state = chunk_gated_delta_rule(
            q.contiguous().unsqueeze(0), k.contiguous().unsqueeze(0), v.contiguous().unsqueeze(0),
            g=g.unsqueeze(0), beta=beta.unsqueeze(0), initial_state=initial, output_final_state=True,
            use_qk_l2norm_in_kernel=True, cu_seqlens=context.cu_seqlens_q, cu_seqlens_cpu=cpu_cu_seqlens,
        )
        recurrent_states.index_copy_(0, slots, final_state)
    else:
        out = decode_delta(q, k, v, g, beta, slots, recurrent_states)
    out = layer.norm(out.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim))
    return projections.out_proj(out.reshape(n, layer.value_dim))


class Qwen35Runtime(nn.Module):
    """Tensor-parallel size one. The reference and batched paths share the target weights."""

    def __init__(self, path, fused_dense_int8=False):
        super().__init__()
        from infer_opt.qwen3_5 import Qwen3_5ForCausalLM

        self.quantized = (Path(path) / "quantization.json").is_file()
        if self.quantized:
            self.reference = Qwen3_5ForCausalLM.from_quantized_dir(path, device="cuda", kernels="fla-delta")
        else:
            self.reference = Qwen3_5ForCausalLM.from_pretrained_dir(
                path, device="cuda", dtype=torch.bfloat16, kernels="fla-delta", mtp=False,
            )
        # The packed loader also loads the draft head when the checkpoint includes it.
        self.reference.mtp = None
        config = self.reference.config
        self.attention = nn.ModuleDict({
            str(i): Attention(config.num_attention_heads, config.head_dim, config.head_dim ** -0.5,
                              config.num_key_value_heads)
            for i, kind in enumerate(config.layer_types) if kind == "full_attention"
        })
        self.num_full_layers = len(self.attention)
        self.num_delta_layers = len(config.layer_types) - self.num_full_layers
        conv_dim = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        conv_dim += config.linear_num_value_heads * config.linear_value_head_dim
        self.conv_shape = (conv_dim, config.linear_conv_kernel_dim)
        self.recurrent_shape = (config.linear_num_value_heads, config.linear_key_head_dim,
                                config.linear_value_head_dim)
        embed = self.reference.model.language_model.embed_tokens.weight
        self.state_bytes_per_slot = self.num_delta_layers * (
            self.conv_shape[0] * self.conv_shape[1] * embed.element_size()
            + self.recurrent_shape[0] * self.recurrent_shape[1] * self.recurrent_shape[2] * 4
        )
        self.register_buffer("conv_states", None, persistent=False)
        self.register_buffer("recurrent_states", None, persistent=False)
        self.ffn_graphs = None
        self.dense_int8 = None
        if fused_dense_int8:
            from nanovllm.layers.qwen35_dense_int8 import Qwen35AttentionProjections

            self.dense_int8 = Qwen35AttentionProjections(self.reference.model.language_model.layers)

    def dense_int8_stats(self):
        return self.dense_int8.stats() if self.dense_int8 is not None else {}

    def prepare_compiled(self, max_num_batched_tokens, max_num_seqs):
        from nanovllm.layers.qwen35_ffn_graph import Qwen35FFNGraphs

        self.ffn_graphs = Qwen35FFNGraphs(
            self.reference.model.language_model, max_num_batched_tokens, max_num_seqs,
        )

    def graph_stats(self):
        return self.ffn_graphs.stats() if self.ffn_graphs is not None else {}

    def allocate_states(self, num_slots):
        embed = self.reference.model.language_model.embed_tokens.weight
        self.conv_states = embed.new_empty(self.num_delta_layers, num_slots, *self.conv_shape)
        self.recurrent_states = torch.empty(
            self.num_delta_layers, num_slots, *self.recurrent_shape, device=embed.device, dtype=torch.float32,
        )

    def forward(self, input_ids, positions):
        context = get_context()
        lm = self.reference.model.language_model
        hidden = lm.embed_tokens(input_ids)
        rope = lm.rotary_emb(hidden, positions.view(1, 1, -1))
        slots = context.state_slots.long()
        cpu_cu_seqlens = None
        if context.is_prefill:
            cpu_cu_seqlens = torch.tensor(
                [0, *accumulate(context.prefill_lengths)], dtype=torch.int32, device="cpu",
            )
        delta_index = 0
        for i, layer in enumerate(lm.layers):
            normed = layer.input_layernorm(hidden)
            if layer.block_type == "linear_attention":
                projections = layer.linear_attn if self.dense_int8 is None else self.dense_int8[i]
                output = _delta_attention(
                    layer.linear_attn, normed, self.conv_states[delta_index],
                    self.recurrent_states[delta_index], slots, cpu_cu_seqlens, projections,
                )
                delta_index += 1
            else:
                projections = layer.self_attn if self.dense_int8 is None else self.dense_int8[i]
                output = _paged_attention(layer.self_attn, self.attention[str(i)], normed, rope, projections)
            if self.ffn_graphs is not None:
                hidden = self.ffn_graphs.run(i, hidden, output, context.is_prefill)
            else:
                hidden = hidden + output
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return lm.norm(hidden)

    def compute_logits(self, hidden):
        context = get_context()
        if context.is_prefill:
            hidden = hidden.index_select(0, context.cu_seqlens_q[1:] - 1)
        return self.reference.lm_head(hidden)


Qwen35MoeRuntime = Qwen35Runtime
