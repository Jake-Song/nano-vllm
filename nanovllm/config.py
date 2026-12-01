import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    compile_cudagraph: bool = False
    fused_dense_int8: bool = False
    hf_config: AutoConfig | SimpleNamespace | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    num_state_slots: int = 0

    @property
    def is_qwen35_moe(self):
        return getattr(self.hf_config, "model_type", None) == "qwen3_5_moe_text"

    @property
    def is_qwen35(self):
        return getattr(self.hf_config, "model_type", None) in ("qwen3_5_text", "qwen3_5_moe_text")

    def __post_init__(self):
        path = Path(self.model)
        assert path.is_dir()
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        raw = json.loads((path / "config.json").read_text())
        if raw.get("model_type") in ("qwen3_5", "qwen3_5_moe"):
            quantization = path / "quantization.json"
            if quantization.is_file():
                if json.loads(quantization.read_text()).get("format") != "infer_opt.int8":
                    raise ValueError("Qwen3.5 quantized checkpoints require infer_opt.int8")
            else:
                text = raw["text_config"]
                if (text.get("dtype") != "bfloat16"
                        or raw.get("quantization_config") or text.get("quantization_config")):
                    raise ValueError("Expected a native Qwen3.5 BF16 or infer_opt.int8 checkpoint")
                if self.fused_dense_int8:
                    raise ValueError("fused_dense_int8 requires quantized weights")
            if self.tensor_parallel_size != 1:
                raise ValueError("Qwen3.5 requires tensor_parallel_size=1")
            if self.compile_cudagraph and self.enforce_eager:
                raise ValueError("compile_cudagraph and enforce_eager are mutually exclusive")
            self.enforce_eager = not self.compile_cudagraph
            self.hf_config = SimpleNamespace(**raw["text_config"])
            self.hf_config.dtype = getattr(torch, self.hf_config.dtype)
        else:
            if self.fused_dense_int8:
                raise ValueError("fused_dense_int8 supports Qwen3.5 INT8 attention projections")
            if self.compile_cudagraph:
                raise ValueError("compile_cudagraph currently supports Qwen3.5")
            self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
