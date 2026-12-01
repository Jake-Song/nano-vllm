"""Compiled, token-bucketed CUDA graphs for Qwen3.5 dense and MoE FFNs."""

from bisect import bisect_left
from time import perf_counter

import torch
from torch.nn import functional as F

from infer_opt.moe_kernels import selected_int8_experts
from infer_opt.moe_prefill import grouped_int8_experts_op
from infer_opt.quant import int8_linear
from nanovllm.layers.qwen35_bf16_experts import bf16_experts


@torch.library.custom_op("nanovllm::qwen35_topk", mutates_args=())
def _router(x: torch.Tensor, w: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep BF16 router GEMM, FP32 softmax and tie handling identical to infer-opt.
    probabilities = F.softmax(F.linear(x, w), dim=-1, dtype=torch.float32)
    weights, ids = torch.topk(probabilities, top_k, dim=-1)
    return ids, (weights / weights.sum(-1, keepdim=True)).to(x.dtype)


@_router.register_fake
def _fake_router(x, w, top_k):
    shape = (x.size(0), top_k)
    return x.new_empty(shape, dtype=torch.int64), x.new_empty(shape)


def _post_attention_norm(residual, norm, eps):
    x = residual.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + norm.float())).to(residual.dtype)


def _block(hidden, attention, norm, router, gu, gs, down, ds, sg, sgs, su, sus,
           sd, sds, shared_router, eps, top_k):
    residual = hidden + attention
    x = _post_attention_norm(residual, norm, eps)
    ids, weights = _router(x, router, top_k)
    if gs is None:
        routed = bf16_experts(x, ids, weights, gu, down)
    elif x.size(0) <= 5:
        routed = selected_int8_experts(x, ids, weights, gu, gs, down, ds)
    else:
        routed = grouped_int8_experts_op(x, ids, weights, gu, gs, down, ds, 32, 128, 0, 4)
    gate = _linear(x, sg, sgs)
    up = _linear(x, su, sus)
    shared = _linear(F.silu(gate) * up, sd, sds)
    shared = shared * F.linear(x, shared_router).sigmoid()
    return residual + (routed + shared)


def _layer_args(layer):
    moe = layer.mlp
    experts = moe.experts
    shared = moe.shared_expert
    return (
        layer.post_attention_layernorm.weight, moe.gate.weight, experts.gate_up_proj,
        getattr(experts, "gate_up_scale", None), experts.down_proj, getattr(experts, "down_scale", None),
        shared.gate_proj.weight, getattr(shared.gate_proj, "scale", None), shared.up_proj.weight,
        getattr(shared.up_proj, "scale", None), shared.down_proj.weight, getattr(shared.down_proj, "scale", None),
        moe.shared_expert_gate.weight, layer.post_attention_layernorm.eps, moe.top_k,
    )


def _linear(x, weight, scale):
    return F.linear(x, weight) if scale is None else int8_linear(x, weight, scale)


def _dense_block(hidden, attention, norm, gate, gs, up, us, down, ds, eps):
    residual = hidden + attention
    x = _post_attention_norm(residual, norm, eps)
    activated = F.silu(_linear(x, gate, gs)) * _linear(x, up, us)
    return residual + _linear(activated, down, ds)


def _dense_layer_args(layer):
    mlp = layer.mlp
    norm = layer.post_attention_layernorm
    return (norm.weight, mlp.gate_proj.weight, getattr(mlp.gate_proj, "scale", None),
            mlp.up_proj.weight, getattr(mlp.up_proj, "scale", None),
            mlp.down_proj.weight, getattr(mlp.down_proj, "scale", None), norm.eps)


class Qwen35FFNGraphs:
    """Only the FFN sees padded rows. Token/KV positions and recurrent states keep their original layout."""

    def __init__(self, model, max_num_batched_tokens, max_num_seqs):
        started = perf_counter()
        max_rows = min(2048, max(max_num_batched_tokens, max_num_seqs))
        self.buckets = sorted({min(b, max_rows) for b in (1, 5, 8, 32, 128, 256, 1024, 2048)})
        weight = model.embed_tokens.weight
        shape = (max_rows, weight.size(1))
        self.hidden = weight.new_zeros(shape)
        self.attention = weight.new_zeros(shape)
        self.output = weight.new_empty(shape)
        self.graphs = {}
        self.counts = {
            phase: dict(calls=0, replays=0, real_rows=0, graph_rows=0) for phase in ("prefill", "decode")
        }
        # The manually captured graph owns replay. Inductor compiles/fuses the FFN
        # while preserving eager low-precision cast boundaries in pointwise math.
        if model.config.num_experts:
            block, layer_args = _block, _layer_args
            weight_format = "W8A16" if hasattr(model.layers[0].mlp.experts, "gate_up_scale") else "BF16"
            self.ffn_kind = f"routed and shared {weight_format} MoE FFN"
        else:
            block, layer_args = _dense_block, _dense_layer_args
            self.ffn_kind = ("dense W8A16 FFN" if hasattr(model.layers[0].mlp.gate_proj, "scale")
                             else "dense BF16 FFN")
        compiled = torch.compile(block, fullgraph=True, dynamic=False, backend="inductor",
                                 options={"triton.cudagraphs": False, "emulate_precision_casts": True})
        args = [layer_args(layer) for layer in model.layers]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode(), torch.cuda.stream(stream):
            for size in reversed(self.buckets):
                inputs = (self.hidden[:size], self.attention[:size])
                destination = self.output[:size]
                # Compilation, custom kernel JIT and cuBLAS initialization precede capture.
                destination.copy_(compiled(*inputs, *args[0]))
                stream.synchronize()
                for i, tensors in enumerate(args):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool, stream=stream):
                        destination.copy_(compiled(*inputs, *tensors))
                    self.graphs[i, size] = graph
        torch.cuda.current_stream().wait_stream(stream)
        stream.synchronize()
        self.prepared_seconds = perf_counter() - started

    def run(self, layer_index, hidden, attention, is_prefill):
        rows = hidden.size(0)
        capacity = self.buckets[-1]
        counts = self.counts["prefill" if is_prefill else "decode"]
        counts["calls"] += 1
        counts["real_rows"] += rows
        result = torch.empty_like(hidden) if rows > capacity else self.output[:rows]
        for start in range(0, rows, capacity):
            end = min(start + capacity, rows)
            used = end - start
            bucket = self.buckets[bisect_left(self.buckets, used)]
            self.hidden[:used].copy_(hidden[start:end])
            self.attention[:used].copy_(attention[start:end])
            # All FFN operations are independent across input rows. Keep padding
            # finite and deterministic for the grouped expert routing schedule.
            if used < bucket:
                self.hidden[used:bucket].zero_()
                self.attention[used:bucket].zero_()
            self.graphs[layer_index, bucket].replay()
            if rows > capacity:
                result[start:end].copy_(self.output[:used])
            counts["replays"] += 1
            counts["graph_rows"] += bucket
        # Graph-private scratch is dead after each replay, and graphs execute
        # serially. The next layer consumes this external buffer before reuse.
        return result

    def stats(self):
        return {
            "scope": f"post-attention residual + RMSNorm + {self.ffn_kind} + residual",
            "compiler": "torch.compile/inductor/fullgraph",
            "cudagraph_mode": "piecewise",
            "captured_graphs": len(self.graphs),
            "buckets": self.buckets.copy(),
            "prepared_seconds": self.prepared_seconds,
            **{phase: counts.copy() for phase, counts in self.counts.items()},
        }
