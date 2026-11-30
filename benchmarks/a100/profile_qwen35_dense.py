"""Time the original and fused attention projections on all 130 real weight matrices."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import torch

from nanovllm.layers.qwen35_dense_int8 import MarlinAttentionLinear
from nanovllm.models.qwen35_moe import Qwen35MoeRuntime


def run_projections(modules, inputs, fused):
    for projection in modules:
        x = inputs[projection.original.in_features]
        if fused:
            projection(x)
        else:
            projection.original(x)


def time_pass(modules, inputs, fused):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    run_projections(modules, inputs, fused)
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    model = Qwen35MoeRuntime(str(args.model), fused_dense_int8=True)
    modules = [m for m in model.dense_int8.modules() if isinstance(m, MarlinAttentionLinear)]
    elements = sum(m.original.weight.numel() for m in modules)
    if (len(modules), elements) != (130, 1_279_262_720):
        raise RuntimeError(f"Unexpected attention projections: {len(modules)} matrices, {elements} weights")
    shapes = Counter(tuple(m.original.weight.shape) for m in modules)
    result = dict(model=str(args.model), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, projections=len(modules), weight_elements=elements,
                  weight_shapes=[dict(out_features=n, in_features=k, count=v) for (n, k), v in sorted(shapes.items())],
                  input="fixed seeded synthetic BF16 activations; real checkpoint weights",
                  timing="CUDA event elapsed time across all projections on the current stream; alternating order",
                  rows=[])
    widths = sorted({m.original.in_features for m in modules})
    for rows in (8, 9, 32, 64, 128, 256, 1024, 2048):
        inputs = {k: torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) for k in widths}
        for fused in (False, True):
            run_projections(modules, inputs, fused)
        torch.cuda.synchronize()
        times = {False: [], True: []}
        for trial in range(6):
            for fused in ((False, True) if trial % 2 == 0 else (True, False)):
                times[fused].append(time_pass(modules, inputs, fused))
        base, candidate = median(times[False]), median(times[True])
        result["rows"].append(dict(rows=rows, baseline_ms=times[False], candidate_ms=times[True],
                                   baseline_median_ms=base, candidate_median_ms=candidate, speedup=base / candidate))
        print(f"{rows:4d} rows  original {base:7.2f} ms  candidate {candidate:7.2f} ms  {base/candidate:.2f}x",
              flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
