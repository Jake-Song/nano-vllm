<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |

### Qwen3.5 MoE W8A16 batch benchmark

The text backend for `Jakemu/Qwen3.5-35B-A3B-int8-g128-mtp` uses one GPU, eager execution,
and MTP off. It loads the published group-128 INT8 weights through `infer-opt`.
Full-attention layers use paged KV. Gated DeltaNet layers keep convolution and recurrent
state per active request. The report records the state-slot capacity and observed decode batch sizes.

Use a CUDA environment with the project dependencies and `flash-linear-attention==0.6.0`.
Point `PYTHONPATH` at this checkout and the `infer-opt` checkout at
`1b10044b51af7dd3268fe7b527e5be525db72261`. From the nano-vLLM repository root, run:

```bash
export PYTHONPATH="$PWD:/path/to/infer-opt${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_COMPILE_DISABLE=1
checkpoint=$(hf download Jakemu/Qwen3.5-35B-A3B-int8-g128-mtp \
    --revision 331d7db90ac4b9768c3f4a7bcd64d3b29bb9d388)
python benchmarks/a100/validate_qwen35.py --model "$checkpoint" --output validation.json &&
python bench.py --engine nano-vllm --model "$checkpoint" --enforce-eager \
    --max-num-seqs 256 --max-num-batched-tokens 2048 --repeat 3 --output benchmark.json
```

The validation run compares singleton and mixed-batch logits on the same forced token histories.
The measured workload submits 256 requests, with 142,827 input tokens and 133,966 output tokens.
On a Vast.ai A100 PCIe 80 GB the three trials delivered 889.45, 977.73 and 968.78 output tokens/s
(median 968.78). The largest observed decode batch contained 256 requests.
[Raw timings, environment and validation results](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off.json)

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
