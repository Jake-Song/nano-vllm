import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import pairwise
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean, median, quantiles
from threading import Thread
from time import perf_counter


VRAM_INTERVAL_MS = 100


def register_vllm_qwen35_compile_model():
    # The worker extension is a sibling of the benchmark fixtures. Spawned
    # multiprocessing children inherit this import path and fresh registries.
    path = str(Path(__file__).resolve().parent / "benchmarks" / "a100")
    if path not in sys.path:
        sys.path.insert(0, path)
    import qwen35_compile_worker

    return qwen35_compile_worker.Qwen35CompileWorker


if __name__ == "__mp_main__" and os.environ.get("NANOVLLM_BENCH_QWEN35_COMPILE_MODEL") == "1":
    register_vllm_qwen35_compile_model()


@dataclass
class RequestTiming:
    submitted_at: float
    token_times: list[float] = field(default_factory=list)
    finished_at: float | None = None

    def record(self, now, new_tokens, finished):
        if new_tokens not in (0, 1):
            raise RuntimeError("Per-token timing requires one output token per request per step")
        if new_tokens:
            self.token_times.append(now)
        if finished:
            self.finished_at = now


@dataclass
class CacheUsage:
    capacity_blocks: int = 0
    block_tokens: int = 0
    peak_fraction: float | None = None
    hybrid_groups: bool = False
    group_capacity_tokens: int | None = None
    preemptions: int | None = None

    def observe(self, fraction):
        if self.peak_fraction is None or fraction > self.peak_fraction:
            self.peak_fraction = fraction

    def stats(self):
        if self.peak_fraction is None:
            raise RuntimeError("No KV cache samples were reported")
        used_blocks = round(self.peak_fraction * self.capacity_blocks)
        stats = {
            "peak_percent": 100 * self.peak_fraction,
            "peak_used_blocks": used_blocks,
            "capacity_blocks": self.capacity_blocks,
            "block_tokens": None if self.hybrid_groups else self.block_tokens,
            "peak_used_token_slots": None if self.hybrid_groups else used_blocks * self.block_tokens,
            "capacity_token_slots": self.group_capacity_tokens if self.hybrid_groups else self.capacity_blocks * self.block_tokens,
        }
        if self.preemptions is not None:
            stats["preemptions"] = self.preemptions
        return stats


class VramSampler:
    def __init__(self, gpu_id):
        self.command = [
            "nvidia-smi", "-i", gpu_id, "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]

    def __enter__(self):
        initial = subprocess.check_output(self.command, text=True, timeout=10)
        self.peak_mib = int(initial.strip())
        self.samples = 1
        self.process = subprocess.Popen(
            [*self.command, f"--loop-ms={VRAM_INTERVAL_MS}"],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        for line in self.process.stdout:
            if line.strip().isdigit():
                self.peak_mib = max(self.peak_mib, int(line))
                self.samples += 1

    def __exit__(self, exc_type, exc, traceback):
        stopped_early = self.process.poll() is not None
        if not stopped_early:
            self.process.terminate()
        self.process.wait()
        self.thread.join()
        self.process.stdout.close()
        if stopped_early and exc_type is None:
            raise RuntimeError("nvidia-smi VRAM sampling stopped before the benchmark ended")


def make_workload(num_seqs, input_lengths, output_lengths, seed):
    rng = Random(seed)
    prompts = [
        [rng.randint(0, 10000) for _ in range(rng.randint(*input_lengths))]
        for _ in range(num_seqs)
    ]
    lengths = [rng.randint(*output_lengths) for _ in prompts]
    return prompts, lengths


def graph_buckets(limit, preferred):
    return sorted({size for size in (*preferred, limit) if 1 <= size <= limit})


def graph_dispatch_rows(counter):
    return [dict(phase=phase, mode=mode, real_tokens=real, padded_tokens=padded, steps=count)
            for (phase, mode, real, padded), count in sorted(counter.items())]


def source_digest(directory, files):
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(directory)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def hybrid_metadata(engine, model):
    import infer_opt

    config = engine.model_runner.config
    root = Path(__file__).resolve().parent
    infer_dir = Path(infer_opt.__file__).resolve().parent
    checkpoint = Path(model)
    manifest = checkpoint / "release_manifest.json"
    if not manifest.exists():
        manifest = checkpoint / "publish_manifest.json"
    release = json.loads(manifest.read_text()) if manifest.exists() else {}
    commit = checkpoint / ".cache/huggingface/download/config.json.metadata"
    revision = commit.read_text().splitlines()[0] if commit.is_file() else None
    if checkpoint.parent.name == "snapshots":
        revision = checkpoint.name
    model_id = release.get("repo") or release.get("repo_id")
    if not model_id and checkpoint.parent.name == "snapshots" and checkpoint.parent.parent.name.startswith("models--"):
        model_id = checkpoint.parent.parent.name.removeprefix("models--").replace("--", "/")
    packages = {}
    for name in ("flash-attn", "flash-linear-attention", "fla-core", "transformers", "triton"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return {
        "model_id": model_id,
        "model_revision": revision,
        "mtp": False,
        "weight_format": "infer_opt.int8" if engine.model_runner.model.quantized else "bfloat16",
        "enforce_eager": config.enforce_eager,
        "state_slots": config.num_state_slots,
        "state_bytes_per_slot": engine.model_runner.model.state_bytes_per_slot,
        "packages": packages,
        "nano_source_sha256": source_digest(root, [root / "bench.py", *(root / "nanovllm").rglob("*.py")]),
        "infer_opt_source_sha256": source_digest(infer_dir, infer_dir.rglob("*.py")),
    }


def time_nano_batch(engine, prompts, params, cache_usage, decode_batches):
    timings = []
    pending = []
    block_manager = engine.scheduler.block_manager
    start = perf_counter()
    for prompt, sampling_params in zip(prompts, params):
        timing = RequestTiming(perf_counter())
        engine.add_request(prompt, sampling_params)
        # add_request appends this sequence to the waiting queue.
        pending.append((engine.scheduler.waiting[-1], timing))
        timings.append(timing)

    while pending:
        _, step_tokens = engine.step()
        now = perf_counter()
        if step_tokens < 0:
            decode_batches[-step_tokens] += 1
        cache_usage.observe(len(block_manager.used_block_ids) / cache_usage.capacity_blocks)
        remaining = []
        for seq, timing in pending:
            new_tokens = seq.num_completion_tokens - len(timing.token_times)
            timing.record(now, new_tokens, seq.is_finished)
            if not seq.is_finished:
                remaining.append((seq, timing))
        pending = remaining
    return timings, perf_counter() - start


def time_vllm_batch(engine, prompts, params, decode_emissions):
    timings = {}
    start = perf_counter()
    for index, (prompt, sampling_params) in enumerate(zip(prompts, params)):
        request_id = str(index)
        timings[request_id] = RequestTiming(perf_counter())
        engine.add_request(request_id, {"prompt_token_ids": prompt}, sampling_params)

    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = perf_counter()
        decode_rows = 0
        for output in outputs:
            new_tokens = len(output.outputs[0].token_ids)
            timing = timings[output.request_id]
            if timing.token_times and new_tokens:
                decode_rows += 1
            timing.record(now, new_tokens, output.finished)
        if decode_rows:
            decode_emissions[decode_rows] += 1
    return list(timings.values()), perf_counter() - start


def check_vllm_reference(engine, fixture):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    cases = json.loads(fixture.read_text())["cases"]
    rows = []
    pending = {i: 0 for i in range(len(cases))}
    while pending:
        requests = {}
        for i, start in pending.items():
            trace = cases[i]["reference_token_ids"]
            ids = cases[i]["prompt_token_ids"] + trace[:start]
            wanted = list(dict.fromkeys(trace[start:]))
            params = SamplingParams(temperature=0, max_tokens=len(trace) - start,
                                    ignore_eos=True, detokenize=False, logprobs=len(wanted),
                                    logprob_token_ids=wanted, output_kind=RequestOutputKind.FINAL_ONLY)
            key = f"reference-{i}-{start}"
            engine.add_request(key, {"prompt_token_ids": ids}, params)
            requests[key] = (i, start)
        pending = {}
        while engine.has_unfinished_requests():
            for result in engine.step():
                i, start = requests.pop(result.request_id)
                trace = cases[i]["reference_token_ids"]
                output = result.outputs[0]
                if len(output.token_ids) != len(trace) - start:
                    raise RuntimeError("Incomplete reference validation output")
                for pos, (candidate, logp) in enumerate(zip(output.token_ids, output.logprobs, strict=True), start):
                    expected = trace[pos]
                    rows.append(dict(prompt=i, position=pos, reference_token=expected, candidate_token=candidate,
                                     candidate_logprob_gap=logp[candidate].logprob - logp[expected].logprob))
                    if candidate != expected:
                        # Following positions must condition on the original reference continuation.
                        if pos + 1 < len(trace):
                            pending[i] = pos + 1
                        break
        if requests:
            raise RuntimeError("Missing validation requests")
    expected_rows = sum(len(case["reference_token_ids"]) for case in cases)
    if len(rows) != expected_rows or not rows:
        raise RuntimeError("Incomplete teacher-forced positions")
    threshold = 1.0
    return dict(positions=len(rows), top1_matches=sum(r["candidate_token"] == r["reference_token"] for r in rows),
                max_candidate_logprob_gap=threshold, largest_candidate_logprob_gap=max(r["candidate_logprob_gap"] for r in rows),
                passed=all(isfinite(r["candidate_logprob_gap"]) and -1e-5 <= r["candidate_logprob_gap"] <= threshold for r in rows),
                reference_fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                rows=sorted(rows, key=lambda r: (r["prompt"], r["position"])))


def latency_stats(samples):
    if not samples:
        return dict(samples=0, mean=None, p50=None, p95=None, p99=None)
    percentiles = quantiles(samples, n=100, method="inclusive") if len(samples) > 1 else samples * 99
    return dict(
        samples=len(samples),
        mean=1000 * fmean(samples),
        p50=1000 * percentiles[49],
        p95=1000 * percentiles[94],
        p99=1000 * percentiles[98],
    )


def summarize(input_tokens, output_lengths, timings, seconds, slo_ms):
    if [len(timing.token_times) for timing in timings] != output_lengths:
        raise RuntimeError("Observed output lengths differ from the requested lengths")

    ttft, itl, tpot, e2e = [], [], [], []
    met_slo = 0
    for timing in timings:
        if timing.finished_at is None:
            raise RuntimeError("Missing request completion timestamp")
        first, last = timing.token_times[0], timing.token_times[-1]
        first_latency = first - timing.submitted_at
        end_latency = timing.finished_at - timing.submitted_at
        ttft.append(first_latency)
        e2e.append(end_latency)
        itl.extend(b - a for a, b in pairwise(timing.token_times))
        mean_decode_interval = 0.0
        if len(timing.token_times) > 1:
            mean_decode_interval = (last - first) / (len(timing.token_times) - 1)
            tpot.append(mean_decode_interval)
        observed = {"ttft": first_latency, "tpot": mean_decode_interval, "e2e": end_latency}
        met_slo += all(observed[name] <= threshold / 1000 for name, threshold in slo_ms.items())

    output_tokens = sum(output_lengths)
    return {
        "seconds": seconds,
        "requests": len(timings),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "requests_per_second": len(timings) / seconds,
        "output_tokens_per_second": output_tokens / seconds,
        "total_tokens_per_second": (input_tokens + output_tokens) / seconds,
        "slo_goodput_requests_per_second": met_slo / seconds,
        "requests_meeting_slo": met_slo,
        "slo_pass_percent": 100 * met_slo / len(timings),
        "latency_ms": {
            "ttft": latency_stats(ttft),
            "itl": latency_stats(itl),
            "tpot": latency_stats(tpot),
            "e2e": latency_stats(e2e),
        },
    }


def print_trial(trial):
    print(
        f"Trial {trial['trial']}  {trial['seconds']:.2f}s  "
        f"{trial['output_tokens_per_second']:.2f} output tok/s  "
        f"{trial['total_tokens_per_second']:.2f} total tok/s  "
        f"{trial['requests_per_second']:.2f} req/s",
        flush=True,
    )
    for name, stats in trial["latency_ms"].items():
        values = "  ".join(
            f"{key}={stats[key]:.2f}" if stats[key] is not None else f"{key}=n/a"
            for key in ("mean", "p50", "p95", "p99")
        )
        print(f"  {name.upper():4} (ms)  {values}", flush=True)
    print(
        f"  SLO goodput  {trial['slo_goodput_requests_per_second']:.2f} req/s  "
        f"{trial['requests_meeting_slo']}/{trial['requests']} requests "
        f"({trial['slo_pass_percent']:.1f}%)",
        flush=True,
    )
    kv = trial["kv_cache"]
    if kv["peak_used_token_slots"] is None:
        occupancy = f"({kv['peak_used_blocks']}/{kv['capacity_blocks']} physical blocks)"
    else:
        occupancy = f"({kv['peak_used_token_slots']}/{kv['capacity_token_slots']} token slots)"
    print(
        f"  Peak VRAM  {trial['peak_vram_mib']} MiB  "
        f"Peak KV cache  {kv['peak_percent']:.2f}% "
        f"{occupancy}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Measure throughput and engine-step token latency on an offline batch.",
        epilog="Requests are submitted together. Latency is measured at the engine boundary using token IDs.",
    )
    parser.add_argument("--engine", choices=("nano-vllm", "vllm"), default="nano-vllm")
    parser.add_argument("--model", type=Path, default=Path("~/huggingface/Qwen3-0.6B"))
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-num-seqs", type=int, default=512, help="Maximum sequences scheduled per step")
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384, help="Prefill token budget per step")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9,
                        help="GPU memory fraction used to size the engine's KV and recurrent state capacity.")
    parser.add_argument("--min-input-len", type=int, default=100)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--min-output-len", type=int, default=100)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--enforce-eager", action="store_true")
    execution.add_argument("--compile-cudagraph", action="store_true",
                           help="Enable model compilation and CUDA graph capture in both phases.")
    parser.add_argument("--fused-dense-int8", action="store_true",
                        help="Use fused W8A16 GEMMs on Qwen3.5 attention and GDN projections above 8 rows.")
    parser.add_argument("--slo-ttft-ms", type=float, default=2000)
    parser.add_argument("--slo-tpot-ms", type=float, default=50)
    parser.add_argument("--slo-e2e-ms", type=float)
    parser.add_argument("--output", type=Path, help="Write per-trial metrics and configuration as JSON.")
    parser.add_argument("--qwen35-reference", type=Path,
                        help="Check stock vLLM against an infer-opt teacher-forced token fixture before timing.")
    parser.add_argument("--vllm-qwen35-model", choices=("auto", "compile-capable"), default="auto",
                        help="Select vLLM's compile-capable Qwen3.5 implementation for a matched eager control.")
    args = parser.parse_args()
    if args.fused_dense_int8 and args.engine != "nano-vllm":
        parser.error("--fused-dense-int8 requires --engine nano-vllm")
    if args.engine == "vllm" and args.compile_cudagraph:
        # vLLM 0.34 auto-selects breakable graphs on Qwen3.5, which disables Inductor.
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"

    input_lengths = (args.min_input_len, args.max_input_len)
    output_lengths = (args.min_output_len, args.max_output_len)
    if min(args.num_seqs, args.repeat, args.max_num_seqs, args.max_num_batched_tokens) < 1:
        parser.error("request, repeat and scheduler limits must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if any(lo < 1 or lo > hi for lo, hi in (input_lengths, output_lengths)):
        parser.error("token lengths must satisfy 1 <= min <= max")
    if sum((args.max_input_len, args.max_output_len)) > 4096:
        parser.error("maximum input and output lengths must fit within 4096 tokens")
    slo_ms = {"ttft": args.slo_ttft_ms, "tpot": args.slo_tpot_ms}
    if args.slo_e2e_ms is not None:
        slo_ms["e2e"] = args.slo_e2e_ms
    if any(not isfinite(value) or value <= 0 for value in slo_ms.values()):
        parser.error("SLO thresholds must be finite and positive")
    if args.output:
        args.output = args.output.expanduser()
        args.output.parent.mkdir(parents=True, exist_ok=True)

    import torch

    device = torch.cuda.get_device_properties(0)
    uuid = getattr(device, "uuid", None)
    gpu_id = f"GPU-{str(uuid).removeprefix('GPU-')}" if uuid else os.environ.get(
        "CUDA_VISIBLE_DEVICES", "0"
    ).split(",")[0]
    model = str(args.model.expanduser().resolve())
    architecture = None
    if args.engine == "vllm":
        raw = json.loads((Path(model) / "config.json").read_text())
        architecture = next((a for a in raw.get("architectures", []) if a in
                             ("Qwen3_5MoeForCausalLM", "Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration",
                              "Qwen3_5MoeForConditionalGeneration")), None)
    stock_qwen35 = architecture is not None
    text_only_wrapper = stock_qwen35 and architecture.endswith("ForConditionalGeneration")
    if args.qwen35_reference and not stock_qwen35:
        parser.error("--qwen35-reference requires a supported Qwen3.5 checkpoint and --engine vllm")
    if args.vllm_qwen35_model != "auto" and not stock_qwen35:
        parser.error("--vllm-qwen35-model requires a supported Qwen3.5 checkpoint and --engine vllm")
    use_compile_model = stock_qwen35 and (args.compile_cudagraph or args.vllm_qwen35_model == "compile-capable")
    engine_config = dict(
        enforce_eager=args.enforce_eager,
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sampling_config = dict(temperature=0.6, ignore_eos=True)
    cache_usage = CacheUsage()
    decode_batches = Counter()
    graph_dispatch = Counter()
    torch.manual_seed(args.seed)
    print(f"Initializing {args.engine} on {device.name}", flush=True)
    with VramSampler(gpu_id) as init_vram:
        if args.engine == "nano-vllm":
            from nanovllm import LLM, SamplingParams

            if args.compile_cudagraph:
                engine_config["compile_cudagraph"] = True
            if args.fused_dense_int8:
                engine_config["fused_dense_int8"] = True
            engine = LLM(model, **engine_config)
            block_manager = engine.scheduler.block_manager
            cache_usage.capacity_blocks = len(block_manager.blocks)
            cache_usage.block_tokens = block_manager.block_size
            run_batch = partial(time_nano_batch, cache_usage=cache_usage, decode_batches=decode_batches)
            sampling_options = {}
        else:
            from vllm import EngineArgs, LLMEngine, SamplingParams
            from vllm.sampling_params import RequestOutputKind
            from vllm.usage.usage_lib import UsageContext
            from vllm.v1.metrics.loggers import StatLoggerBase

            class CacheStatLogger(StatLoggerBase):
                def __init__(self, vllm_config, engine_index=0):
                    self.cache_usage = cache_usage

                def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
                    preemptions = getattr(iteration_stats, "num_preempted_reqs", None)
                    if preemptions is None:
                        preemptions = getattr(scheduler_stats, "num_preempted_reqs", None)
                    if preemptions is not None:
                        self.cache_usage.preemptions = (self.cache_usage.preemptions or 0) + preemptions
                    if scheduler_stats is not None:
                        self.cache_usage.observe(scheduler_stats.kv_cache_usage)
                        if args.compile_cudagraph and (graph := scheduler_stats.cudagraph_stats) is not None:
                            mode = graph.runtime_mode.split(".")[-1].upper()
                            if (iteration_stats and iteration_stats.num_prompt_tokens) or graph.num_unpadded_tokens > args.max_num_seqs:
                                phase = "prefill_or_mixed"
                            elif mode == "FULL":
                                # FULL_AND_PIECEWISE reserves full graphs for uniform decode.
                                phase = "decode"
                            else:
                                phase = "unclassified"
                            graph_dispatch[(phase, mode, graph.num_unpadded_tokens, graph.num_padded_tokens)] += 1

                def log_engine_initialized(self):
                    pass

            vllm_options = dict(enable_prefix_caching=not stock_qwen35)
            if text_only_wrapper:
                vllm_options["language_model_only"] = True
            if stock_qwen35:
                vllm_options.update(mamba_cache_dtype="bfloat16", mamba_ssm_cache_dtype="float32")
            if use_compile_model:
                os.environ["NANOVLLM_BENCH_QWEN35_COMPILE_MODEL"] = "1"
                extension = register_vllm_qwen35_compile_model()
                vllm_options["worker_extension_cls"] = f"{extension.__module__}.{extension.__name__}"
            if args.compile_cudagraph:
                vllm_options.update(
                    cudagraph_metrics=True,
                    compilation_config=dict(
                        mode=3, backend="inductor", cudagraph_mode="FULL_AND_PIECEWISE",
                        prefill_cudagraph_capture_token_sizes=graph_buckets(
                            args.max_num_batched_tokens, (16, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048)),
                        decode_cudagraph_capture_request_sizes=graph_buckets(
                            min(args.max_num_seqs, args.max_num_batched_tokens), (1, 2, 4, 8, 16, *range(32, 257, 16))),
                    ),
                )
            engine = LLMEngine.from_engine_args(
                EngineArgs(
                    model=model, **engine_config, dtype="auto", seed=args.seed,
                    generation_config="vllm", disable_log_stats=False,
                    enable_chunked_prefill=True, stream_interval=1, **vllm_options,
                ),
                usage_context=UsageContext.LLM_CLASS,
                stat_loggers=[CacheStatLogger],
            )
            config = engine.vllm_config.cache_config
            if config.num_gpu_blocks is None or config.block_size is None:
                raise RuntimeError("vLLM did not report its KV block capacity")
            # The vLLM usage fraction excludes the reserved null block.
            cache_usage.capacity_blocks = config.num_gpu_blocks - 1
            cache_usage.block_tokens = config.block_size
            cache_usage.hybrid_groups = stock_qwen35
            if stock_qwen35:
                cache_usage.group_capacity_tokens = config.kv_cache_size_tokens
            run_batch = partial(time_vllm_batch, decode_emissions=decode_batches)
            sampling_options = dict(output_kind=RequestOutputKind.DELTA, detokenize=False)

    prompts, lengths = make_workload(args.num_seqs, input_lengths, output_lengths, args.seed)
    input_tokens = sum(map(len, prompts))
    try:
        engine_version = version(args.engine)
    except PackageNotFoundError:
        engine_version = "source checkout"
    report = {
        "engine": args.engine,
        "engine_version": engine_version,
        "model": model,
        "gpu": device.name,
        "gpu_memory_bytes": device.total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vram_sample_interval_ms": VRAM_INTERVAL_MS,
        "initialization_peak_vram_mib": init_vram.peak_mib,
        "engine_config": engine_config,
        "request_config": {
            "num_seqs": args.num_seqs,
            "input_lengths": input_lengths,
            "output_lengths": output_lengths,
            "seed": args.seed,
            **sampling_config,
        },
        "workload_sha256": hashlib.sha256(json.dumps([prompts, lengths]).encode()).hexdigest(),
        "timing_boundary": "submission and token IDs observed after each engine step",
        "slo_ms": slo_ms,
        "trials": [],
    }
    if args.engine == "nano-vllm" and engine.model_runner.config.is_qwen35:
        section = "qwen35_moe" if engine.model_runner.config.is_qwen35_moe else "qwen35_dense"
        report[section] = hybrid_metadata(engine, model)
        print(f"Hybrid cache: {report[section]['state_slots']} request slots, {cache_usage.capacity_blocks} KV blocks",
              flush=True)
        report["engine_config"]["enforce_eager"] = engine.model_runner.config.enforce_eager
    if stock_qwen35:
        model_config = engine.vllm_config.model_config
        dtype = str(model_config.dtype).removeprefix("torch.")
        section = "qwen35_moe" if "Moe" in architecture else "qwen35_dense"
        report[section] = dict(architecture=architecture, quantization=model_config.quantization, dtype=dtype,
                               kv_cache_dtype=dtype if config.cache_dtype == "auto" else config.cache_dtype,
                               mamba_cache_dtype=config.mamba_cache_dtype,
                               mamba_ssm_cache_dtype=config.mamba_ssm_cache_dtype,
                               mtp=engine.vllm_config.speculative_config is not None,
                               enable_prefix_caching=config.enable_prefix_caching,
                               kv_cache_max_concurrency=config.kv_cache_max_concurrency)
        if text_only_wrapper:
            mm_config = model_config.multimodal_config
            if not mm_config or not mm_config.language_model_only:
                raise RuntimeError("Expected vLLM text-only execution on the original Qwen3.5 checkpoint")
            report[section]["language_model_only"] = True
    if args.compile_cudagraph and args.engine == "vllm":
        compiled = engine.vllm_config.compilation_config
        if compiled.mode.name != "VLLM_COMPILE" or compiled.backend != "inductor" or compiled.use_breakable_cudagraph:
            raise RuntimeError(f"vLLM resolved --compile-cudagraph to {compiled.mode.name} "
                               f"with backend={compiled.backend}, breakable={compiled.use_breakable_cudagraph}")
        report["compiled_execution"] = dict(
            compilation_mode=compiled.mode.name, backend=compiled.backend,
            cudagraph_mode=compiled.cudagraph_mode.name,
            use_breakable_cudagraph=compiled.use_breakable_cudagraph,
            prefill_capture_token_sizes=compiled.prefill_cudagraph_capture_token_sizes,
            decode_capture_request_sizes=compiled.decode_cudagraph_capture_request_sizes,
            worker_compiler_pass_matches=engine.collective_rpc("get_compilation_match_table"),
        )
        if hasattr(engine, "model_executor"):
            from vllm.compilation.counter import compilation_counter
            report["compiled_execution"]["driver_compilation_counter"] = asdict(compilation_counter)
    if use_compile_model:
        workers = engine.collective_rpc("benchmark_qwen35_model_info")
        if not workers:
            raise RuntimeError("No worker returned its Qwen3.5 model class")
        text_arch = architecture.replace("ForConditionalGeneration", "ForCausalLM")
        if any(worker["model_class"].rsplit(".", 1)[-1] != text_arch for worker in workers):
            raise RuntimeError(f"The vLLM worker loaded a different model class than {architecture}")
        report[section]["vllm_model_class"] = workers[0]["model_class"]
        report[section]["vllm_backbone_class"] = workers[0]["backbone_class"]
        if args.compile_cudagraph:
            counters = [worker["compilation_counter"] for worker in workers]
            for counter in counters:
                artifacts = sum(counter[k] for k in ("num_inductor_compiles", "num_compiled_artifacts_loaded",
                                                      "num_aot_artifacts_loaded"))
                if not counter["num_models_seen"] or not artifacts:
                    raise RuntimeError(f"vLLM worker did not compile or load an Inductor model: {counter}")
            report["compiled_execution"]["worker_compilation_counters"] = counters
    if args.qwen35_reference:
        graph_dispatch.clear()
        validation = check_vllm_reference(engine, args.qwen35_reference)
        if args.compile_cudagraph:
            validation["graph_dispatch"] = graph_dispatch_rows(graph_dispatch)
        report["numerical_validation"] = validation
        print(f"Teacher-forced top-1 matches {validation['top1_matches']}/{validation['positions']}", flush=True)
        if not validation["passed"]:
            if args.output:
                args.output.write_text(json.dumps(report, indent=2) + "\n")
            raise RuntimeError("Qwen3.5 token validation exceeded the log-probability tolerance")

    def parameters(output_token_counts):
        return [
            SamplingParams(max_tokens=count, **sampling_config, **sampling_options)
            for count in output_token_counts
        ]

    warm_max = min(48, args.max_output_len)
    warm_prompts, warm_lengths = make_workload(
        args.num_seqs, input_lengths, (min(8, warm_max), warm_max), args.seed + 1,
    )
    print(f"Warm-up  {args.engine}  {args.num_seqs} requests", flush=True)
    warm_timings, _ = run_batch(engine, warm_prompts, parameters(warm_lengths))
    if [len(timing.token_times) for timing in warm_timings] != warm_lengths:
        raise RuntimeError("Warm-up did not produce the requested output lengths")
    print(f"Initialization peak VRAM  {init_vram.peak_mib} MiB", flush=True)
    print("SLO  " + "  ".join(f"{name.upper()} <= {value:g} ms" for name, value in slo_ms.items()), flush=True)

    measured_params = parameters(lengths)
    for index in range(1, args.repeat + 1):
        if args.engine == "nano-vllm":
            engine.scheduler.block_manager.hash_to_block_id.clear()
        elif not stock_qwen35 and not engine.reset_prefix_cache():
            raise RuntimeError("Failed to reset prefix cache between trials")
        decode_batches.clear()
        graph_dispatch.clear()
        if args.compile_cudagraph and args.engine == "nano-vllm":
            graph_before = engine.model_runner.model.graph_stats()
        if args.fused_dense_int8:
            dense_before = engine.model_runner.model.dense_int8_stats()
        cache_usage.peak_fraction = None
        cache_usage.preemptions = None
        print(f"Measuring trial {index}/{args.repeat}", flush=True)
        with VramSampler(gpu_id) as vram:
            timings, elapsed = run_batch(engine, prompts, measured_params)
        trial = {
            "trial": index,
            **summarize(input_tokens, lengths, timings, elapsed, slo_ms),
            "peak_vram_mib": vram.peak_mib,
            "vram_samples": vram.samples,
            "kv_cache": cache_usage.stats(),
        }
        if args.engine == "nano-vllm":
            trial["decode_steps_by_batch_size"] = dict(sorted(decode_batches.items()))
            if args.fused_dense_int8:
                dense_after = engine.model_runner.model.dense_int8_stats()
                report["dense_int8"] = {key: value for key, value in dense_after.items()
                                        if key not in ("prefill", "decode")}
                trial["dense_int8_usage"] = {
                    phase: {key: value - dense_before[phase][key] for key, value in dense_after[phase].items()}
                    for phase in ("prefill", "decode")
                }
            if args.compile_cudagraph:
                graph_after = engine.model_runner.model.graph_stats()
                report["compiled_execution"] = {**graph_after, **engine.model_runner.model_compilation}
                trial["compiled_graph_usage"] = {
                    phase: {key: graph_after[phase][key] - graph_before[phase][key]
                            for key in ("calls", "replays", "real_rows", "graph_rows")}
                    for phase in ("prefill", "decode")
                }
        else:
            trial["engine_steps_by_requests_emitting_subsequent_tokens"] = dict(sorted(decode_batches.items()))
            if args.compile_cudagraph:
                trial["graph_dispatch"] = graph_dispatch_rows(graph_dispatch)
        report["trials"].append(trial)
        report["median_output_tokens_per_second"] = median(t["output_tokens_per_second"] for t in report["trials"])
        print_trial(trial)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
