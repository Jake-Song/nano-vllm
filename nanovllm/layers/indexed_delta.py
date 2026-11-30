"""Single-token gated delta updates on the scheduler's persistent state slots."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_delta(Q, K, V, G, Beta, Slots, States, Out,
                  H: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
                  BV: tl.constexpr):
    row = tl.program_id(0)
    hv = tl.program_id(1)
    h = hv // (HV // H)
    key_dim = tl.arange(0, DK)
    value_dim = tl.program_id(2) * BV + tl.arange(0, BV)
    slot = tl.load(Slots + row).to(tl.int64)
    state_ptr = States + ((slot * HV + hv) * DK + key_dim[:, None]) * DV + value_dim[None, :]
    state = tl.load(state_ptr)
    q = tl.load(Q + (row * H + h) * DK + key_dim).to(tl.float32)
    k = tl.load(K + (row * H + h) * DK + key_dim).to(tl.float32)
    v = tl.load(V + (row * HV + hv) * DV + value_dim).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * (DK ** -0.5)
    k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
    state *= tl.exp(tl.load(G + row * HV + hv))
    beta = tl.load(Beta + row * HV + hv).to(tl.float32)
    delta = beta * (v - tl.sum(state * k[:, None], 0))
    state += k[:, None] * delta[None, :]
    tl.store(state_ptr, state)
    tl.store(Out + (row * HV + hv) * DV + value_dim, tl.sum(state * q[:, None], 0))


def decode_delta(query, key, value, log_decay, beta, slots, states):
    rows, heads, key_dim = query.shape
    value_heads, value_dim = value.shape[1:]
    if triton.next_power_of_2(key_dim) != key_dim or value_dim % 8:
        raise ValueError("indexed delta decode requires power-of-two key width and a value width divisible by 8")
    output = torch.empty_like(value, memory_format=torch.contiguous_format)
    _decode_delta[(rows, value_heads, value_dim // 8)](
        query.contiguous(), key.contiguous(), value.contiguous(), log_decay.contiguous(),
        beta.contiguous(), slots, states, output, heads, value_heads, key_dim, value_dim, 8,
        num_warps=1,
    )
    return output
