"""Check packed nano-vLLM logits against independent infer-opt requests on the loaded checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.utils.context import reset_context


def reference_logits(model, prompts, lengths):
    results = []
    for tokens, steps in zip(prompts, lengths):
        cache = model.new_cache(1, len(tokens) + steps)
        ids = torch.tensor([tokens], device="cuda")
        hidden = model.model.language_model(ids, cache)
        logits = model.lm_head(hidden[:, -1])
        rows = []
        for position in range(steps):
            rows.append(logits.reshape(-1).float().cpu())
            if position + 1 < steps:
                logits = model.decode_step(logits.reshape(1, -1).argmax(-1, keepdim=True), cache)
        results.append(rows)
    return results


def check_dense_projections(model):
    from nanovllm.layers.qwen35_dense_int8 import MarlinAttentionLinear

    generator = torch.Generator(device="cuda").manual_seed(0)
    seen_shapes, checks = set(), []
    for name, module in model.dense_int8.named_modules():
        if not isinstance(module, MarlinAttentionLinear):
            continue
        original = module.original
        width, height = original.weight.shape
        shape = (width, height)
        # Cover every packed weight on the first fused shape. For each matrix
        # shape, also verify the unchanged 8-row branch and a benchmark-sized batch.
        sizes = (9,) if shape in seen_shapes else (8, 9, 256)
        seen_shapes.add(shape)
        for rows in sizes:
            x = torch.randn(rows, height, device=original.weight.device, dtype=original.scale.dtype,
                            generator=generator)
            ref, actual = original(x).float(), module(x).float()
            diff = actual - ref
            relative_l2 = float(diff.norm() / ref.norm().clamp_min(1e-12))
            max_abs = float(diff.abs().max())
            checks.append(dict(module=name, rows=rows, input_features=height, output_features=width,
                               relative_l2=relative_l2, max_abs=max_abs,
                               passed=(max_abs == 0.0 if rows == 8 else relative_l2 <= 0.02)))
    expected = 3 * model.num_delta_layers + 4 * model.num_full_layers
    return dict(passed=sum(c["rows"] == 9 for c in checks) == expected and all(c["passed"] for c in checks),
                expected_projections=expected, fused_relative_l2_limit=0.02, checks=checks)


def check_bf16_experts(model):
    from nanovllm.layers.qwen35_bf16_experts import bf16_experts

    moe = model.reference.model.language_model.layers[0].mlp
    experts = moe.experts
    bank = experts.gate_up_proj
    generator = torch.Generator(device=bank.device).manual_seed(0)
    checks = []
    for rows in (1, 5, 80, 128):
        x = torch.randn((rows, bank.size(-1)), device=bank.device, dtype=bank.dtype, generator=generator)
        probs = moe.gate(x).softmax(-1, dtype=torch.float32)
        weights, ids = probs.topk(moe.top_k, dim=-1)
        weights = (weights / weights.sum(-1, keepdim=True)).to(x.dtype)
        actual = bf16_experts(x, ids, weights, bank, experts.down_proj).float()
        expected = experts(x, ids, weights).float()
        error = actual - expected
        checks.append(dict(rows=rows, max_abs=float(error.abs().max()),
                           relative_l2=float(error.norm() / expected.norm().clamp_min(1e-12))))
    limit = 0.02
    return dict(checks=checks, relative_l2_limit=limit, passed=all(c["relative_l2"] <= limit for c in checks))


def check_group(engine, indices, prompts, refs):
    requests = {}
    for i in indices:
        engine.add_request(prompts[i], SamplingParams(max_tokens=len(refs[i]), ignore_eos=True))
        requests[engine.scheduler.waiting[-1].seq_id] = i

    runner = engine.model_runner
    rows = []
    chunked = mixed_decode = False
    decode_batches = []
    while not engine.is_finished():
        seqs, prefill = engine.scheduler.schedule()
        ids, pos = runner.prepare_prefill(seqs) if prefill else runner.prepare_decode(seqs)
        logits = runner.run_model(ids, pos, prefill).float().cpu()
        reset_context()
        mixed_decode |= not prefill and len(seqs) > 1
        if not prefill:
            decode_batches.append(len(seqs))
        forced = []
        for seq, candidate in zip(seqs, logits, strict=True):
            if prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < len(seq):
                chunked = True
                forced.append(0)  # Scheduler discards the prediction from an unfinished prefill.
                continue
            i = requests[seq.seq_id]
            step = seq.num_completion_tokens
            ref = refs[i][step]
            ref_id, candidate_id = int(ref.argmax()), int(candidate.argmax())
            ref_logp = ref.log_softmax(-1)
            kl = (ref_logp.exp() * (ref_logp - candidate.log_softmax(-1))).sum().item()
            rows.append(dict(prompt=i, position=step, reference_token=ref_id,
                             candidate_token=candidate_id, kl=kl,
                             reference_logit_gap=float(ref[ref_id] - ref[candidate_id])))
            forced.append(ref_id)
        engine.scheduler.postprocess(seqs, forced, prefill)
    if len(rows) != sum(len(refs[i]) for i in indices):
        raise RuntimeError("Incomplete validation trace")
    return dict(rows=rows, chunked_prefill=chunked, mixed_decode=mixed_decode, decode_batch_sizes=decode_batches)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-output", type=Path,
                        help="Write independent teacher-forced token histories for the vLLM comparison.")
    parser.add_argument("--compile-cudagraph", action="store_true")
    parser.add_argument("--fused-dense-int8", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    args = parser.parse_args()
    max_seqs = 9 if args.fused_dense_int8 else 2
    engine = LLM(args.model, enforce_eager=not args.compile_cudagraph, compile_cudagraph=args.compile_cudagraph,
                 fused_dense_int8=args.fused_dense_int8, tensor_parallel_size=1, max_num_seqs=max_seqs,
                 max_model_len=512, max_num_batched_tokens=256, gpu_memory_utilization=args.gpu_memory_utilization)
    source = [
        ("서울의 겨울 날씨를 한 문장으로 설명해 주세요.", 24),
        ("def binary_search(values, target):\n    left = 0\n", 47),
        ("Water freezes when the temperature drops below zero. ", 281),
        ("What is seven times eight? ", 16),
    ]
    prompts = [engine.tokenizer.encode(text * length, add_special_tokens=False)[:length]
               for text, length in source]
    refs = reference_logits(engine.model_runner.model.reference, prompts, [3, 5, 4, 3])
    before = engine.model_runner.model.graph_stats() if args.compile_cudagraph else None
    singles = [check_group(engine, [i], prompts, refs) for i in range(len(prompts))]
    mixed = check_group(engine, [0, 1, 2, 3], prompts, refs)
    reordered = check_group(engine, [2, 3, 1, 0], prompts, refs)
    runs = singles + [mixed, reordered]
    if args.fused_dense_int8:
        # Produce nine distinct sequences reaching decode together, with the same
        # independent, singleton teacher-forced references as the small batches.
        wide_prompts = [prompts[i % len(prompts)][:12 - i // len(prompts)] for i in range(max_seqs)]
        wide_refs = reference_logits(engine.model_runner.model.reference, wide_prompts, [3] * max_seqs)
        wide_before = engine.model_runner.model.dense_int8_stats()
        wide = check_group(engine, range(max_seqs), wide_prompts, wide_refs)
        wide_after = engine.model_runner.model.dense_int8_stats()
        wide["dense_int8_usage"] = {
            phase: {key: value - wide_before[phase][key] for key, value in wide_after[phase].items()}
            for phase in ("prefill", "decode")
        }
        runs.append(wide)
    rows = [row for run in runs for row in run["rows"]]
    # BF16 kernels can break near ties differently. Require close distributions and
    # reject changes for which the reference clearly favored another token.
    passed = all(-1e-5 <= row["kl"] <= 0.05 and row["reference_logit_gap"] <= 1.0 for row in rows)
    passed &= all(run["mixed_decode"] and run["chunked_prefill"] for run in (mixed, reordered))
    result = dict(passed=passed, input_lengths=list(map(len, prompts)), state_slots=engine.model_runner.config.num_state_slots,
                  positions=len(rows), top1_matches=sum(r["reference_token"] == r["candidate_token"] for r in rows),
                  largest_kl=max(r["kl"] for r in rows),
                  largest_reference_logit_gap=max(r["reference_logit_gap"] for r in rows),
                  max_kl=0.05, max_reference_logit_gap=1.0, single=singles, mixed=mixed, reordered=reordered)
    if args.fused_dense_int8:
        dense_checks = check_dense_projections(engine.model_runner.model)
        passed &= (wide["decode_batch_sizes"] == [max_seqs, max_seqs]
                   and wide["dense_int8_usage"]["decode"]["fused_calls"] == 2 * wide_after["projections"]
                   and dense_checks["passed"])
        result["wide_decode"] = wide
        result["projection_checks"] = dense_checks
        result["passed"] = passed
    if engine.model_runner.config.is_qwen35_moe and not engine.model_runner.model.quantized and args.compile_cudagraph:
        checks = check_bf16_experts(engine.model_runner.model)
        passed &= checks["passed"]
        result.update(bf16_expert_checks=checks, passed=passed)
    if args.compile_cudagraph:
        after = engine.model_runner.model.graph_stats()
        evidence = {phase: after[phase]["replays"] - before[phase]["replays"] for phase in ("prefill", "decode")}
        result.update(graph_replays_during_validation=evidence,
                      compiled_execution={**after, **engine.model_runner.model_compilation})
        passed &= all(count > 0 for count in evidence.values())
        result["passed"] = passed
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise SystemExit("Qwen3.5 mixed-batch validation failed")
    if args.reference_output:
        cases = [dict(prompt_token_ids=prompt, reference_token_ids=[int(row.argmax()) for row in history])
                 for prompt, history in zip(prompts, refs, strict=True)]
        args.reference_output.write_text(json.dumps({"cases": cases}, indent=2) + "\n")
    print(f"Validated {len(rows)} teacher-forced positions across singleton and mixed requests.")


if __name__ == "__main__":
    main()
