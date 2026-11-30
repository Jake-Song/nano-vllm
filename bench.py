import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import pairwise
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from threading import Thread
from time import perf_counter


VRAM_INTERVAL_MS = 100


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

    def observe(self, fraction):
        if self.peak_fraction is None or fraction > self.peak_fraction:
            self.peak_fraction = fraction

    def stats(self):
        if self.peak_fraction is None:
            raise RuntimeError("No KV cache samples were reported")
        used_blocks = round(self.peak_fraction * self.capacity_blocks)
        return {
            "peak_percent": 100 * self.peak_fraction,
            "peak_used_blocks": used_blocks,
            "capacity_blocks": self.capacity_blocks,
            "block_tokens": self.block_tokens,
            "peak_used_token_slots": used_blocks * self.block_tokens,
            "capacity_token_slots": self.capacity_blocks * self.block_tokens,
        }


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


def time_nano_batch(engine, prompts, params, cache_usage):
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
        engine.step()
        now = perf_counter()
        cache_usage.observe(len(block_manager.used_block_ids) / cache_usage.capacity_blocks)
        remaining = []
        for seq, timing in pending:
            new_tokens = seq.num_completion_tokens - len(timing.token_times)
            timing.record(now, new_tokens, seq.is_finished)
            if not seq.is_finished:
                remaining.append((seq, timing))
        pending = remaining
    return timings, perf_counter() - start


def time_vllm_batch(engine, prompts, params):
    timings = {}
    start = perf_counter()
    for index, (prompt, sampling_params) in enumerate(zip(prompts, params)):
        request_id = str(index)
        timings[request_id] = RequestTiming(perf_counter())
        engine.add_request(request_id, {"prompt_token_ids": prompt}, sampling_params)

    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = perf_counter()
        for output in outputs:
            new_tokens = len(output.outputs[0].token_ids)
            timings[output.request_id].record(now, new_tokens, output.finished)
    return list(timings.values()), perf_counter() - start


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
    print(
        f"  Peak VRAM  {trial['peak_vram_mib']} MiB  "
        f"Peak KV cache  {kv['peak_percent']:.2f}% "
        f"({kv['peak_used_token_slots']}/{kv['capacity_token_slots']} token slots)",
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
    parser.add_argument("--min-input-len", type=int, default=100)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--min-output-len", type=int, default=100)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--slo-ttft-ms", type=float, default=2000)
    parser.add_argument("--slo-tpot-ms", type=float, default=50)
    parser.add_argument("--slo-e2e-ms", type=float)
    parser.add_argument("--output", type=Path, help="Write per-trial metrics and configuration as JSON.")
    args = parser.parse_args()

    input_lengths = (args.min_input_len, args.max_input_len)
    output_lengths = (args.min_output_len, args.max_output_len)
    if args.num_seqs < 1 or args.repeat < 1:
        parser.error("--num-seqs and --repeat must be positive")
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
    engine_config = dict(
        enforce_eager=args.enforce_eager,
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_batched_tokens=16384,
        max_num_seqs=512,
        gpu_memory_utilization=0.9,
    )
    sampling_config = dict(temperature=0.6, ignore_eos=True)
    cache_usage = CacheUsage()
    torch.manual_seed(args.seed)
    print(f"Initializing {args.engine} on {device.name}", flush=True)
    with VramSampler(gpu_id) as init_vram:
        if args.engine == "nano-vllm":
            from nanovllm import LLM, SamplingParams

            engine = LLM(model, **engine_config)
            block_manager = engine.scheduler.block_manager
            cache_usage.capacity_blocks = len(block_manager.blocks)
            cache_usage.block_tokens = block_manager.block_size
            run_batch = partial(time_nano_batch, cache_usage=cache_usage)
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
                    if scheduler_stats is not None:
                        self.cache_usage.observe(scheduler_stats.kv_cache_usage)

                def log_engine_initialized(self):
                    pass

            engine = LLMEngine.from_engine_args(
                EngineArgs(
                    model=model, **engine_config, dtype="auto", seed=args.seed,
                    generation_config="vllm", disable_log_stats=False,
                    enable_prefix_caching=True, enable_chunked_prefill=True, stream_interval=1,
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
            run_batch = time_vllm_batch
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
        elif not engine.reset_prefix_cache():
            raise RuntimeError("Failed to reset prefix cache between trials")
        cache_usage.peak_fraction = None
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
        report["trials"].append(trial)
        print_trial(trial)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
