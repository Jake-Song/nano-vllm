"""BF16 routed experts using infer-opt's device-side routing, SwiGLU and reduction."""

import torch
import triton
import triton.language as tl

from infer_opt.moe_prefill import _combine, _swiglu, route_schedule, tile_schedule


@triton.jit
def _expert_matmul(X, Weight, Order, Ends, Tiles, Out, EXPERTS: tl.constexpr,
                   K: tl.constexpr, N: tl.constexpr, TOP: tl.constexpr, GATE_UP: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    if tile < tl.load(Tiles + EXPERTS - 1):
        lo, hi = 0, EXPERTS
        while lo < hi:
            mid = (lo + hi) // 2
            past = tile >= tl.load(Tiles + mid)
            lo = tl.where(past, mid + 1, lo)
            hi = tl.where(past, hi, mid)
        expert = lo
        first_tile = tl.load(Tiles + expert - 1, expert > 0, other=0)
        start = tl.load(Ends + expert - 1, expert > 0, other=0)
        end = tl.load(Ends + expert)
        rows = start + (tile - first_tile) * BM + tl.arange(0, BM)
        assignments = tl.load(Order + rows, rows < end, other=0)
        source = assignments // TOP if GATE_UP else rows
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        bank = Weight + expert.to(tl.int64) * N * K
        acc = tl.zeros((BM, BN), tl.float32)
        for block in range(tl.cdiv(K, BK)):
            k = block * BK + tl.arange(0, BK)
            x = tl.load(X + source[:, None] * K + k[None, :],
                        (rows[:, None] < end) & (k[None, :] < K), other=0)
            w = tl.load(bank + cols[None, :] * K + k[:, None],
                        (cols[None, :] < N) & (k[:, None] < K), other=0)
            acc = tl.dot(x, w, acc)
        dest = rows if GATE_UP else assignments
        tl.store(Out + dest[:, None] * N + cols[None, :], acc,
                 (rows[:, None] < end) & (cols[None, :] < N))


@torch.library.custom_op("nanovllm::qwen35_bf16_experts", mutates_args=())
def bf16_experts(x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                 gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    tokens, top = ids.shape
    experts, twice_mid, hidden = gate_up.shape
    mid = twice_mid // 2
    assignments = tokens * top
    bm, bn, bk = 16, 64, 64
    order, counts, ends = route_schedule(ids, experts)
    tiles = tile_schedule(counts, bm)
    # Sum of per-expert tile counts has both bounds, even for empty experts.
    max_tiles = min(assignments, triton.cdiv(assignments, bm) + experts - 1)
    projected = x.new_empty((assignments, twice_mid))
    activated = x.new_empty((assignments, mid))
    routed = x.new_empty((assignments, hidden))
    result = torch.empty_like(x)
    _expert_matmul[(max_tiles, triton.cdiv(twice_mid, bn))](
        x, gate_up, order, ends, tiles, projected, experts, hidden, twice_mid, top, True, bm, bn, bk)
    _swiglu[(triton.cdiv(assignments * mid, 256),)](
        projected, activated, assignments * mid, mid, 256, enable_fp_fusion=False)
    _expert_matmul[(max_tiles, triton.cdiv(hidden, bn))](
        activated, down, order, ends, tiles, routed, experts, mid, hidden, top, False, bm, bn, bk)
    _combine[(tokens, triton.cdiv(hidden, 256))](
        routed, ids, weights, result, hidden, top, triton.next_power_of_2(top), 256, enable_fp_fusion=False)
    return result


@bf16_experts.register_fake
def _fake_bf16_experts(x, ids, weights, gate_up, down):
    return torch.empty_like(x)
