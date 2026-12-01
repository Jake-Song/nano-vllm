"""Losslessly pack an infer-opt Qwen3.5 dense or MoE target for vLLM compressed-tensors."""

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def text_name(name):
    return name.replace("model.language_model.", "model.", 1)


def pack_w8(matrix):
    """Compressed-tensors stores four unsigned, bias-128 codes per INT32 along K."""
    if matrix.ndim != 2 or matrix.dtype != torch.int8 or matrix.size(1) % 128:
        raise ValueError(f"Unexpected group-128 matrix: {matrix.shape} {matrix.dtype}")
    signed_bytes = matrix.contiguous().view(torch.uint8)
    packed = signed_bytes.bitwise_xor(128).view(torch.int32)
    # Verify every code, including the most-negative value, before publishing a shard.
    if not torch.equal(packed.view(torch.uint8).bitwise_xor(128), signed_bytes):
        raise RuntimeError("W8 packing failed the exact round trip")
    return packed


def projection(name, tensor, kind, shape):
    n, k = shape
    if kind == "weight":
        if tuple(tensor.shape) != (n, k):
            raise ValueError(f"Invalid weight shape for {name}: {tensor.shape}")
        yield name + ".weight_packed", pack_w8(tensor)
        yield name + ".weight_shape", torch.tensor([n, k], dtype=torch.int64)
    else:
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != (n, k // 128):
            raise ValueError(f"Invalid BF16 group scales for {name}: {tensor.shape}")
        yield name + ".weight_scale", tensor.clone(memory_format=torch.contiguous_format)


def convert_tensor(name, tensor, modules, ignore, consumed):
    if name.startswith("mtp."):
        return
    module, suffix = name.rsplit(".", 1)
    spec = modules.get(module)
    new_name = text_name(module)
    if spec is None:
        if not tensor.is_floating_point():
            raise ValueError(f"Unknown target tensor {name} with dtype {tensor.dtype}")
        if suffix == "weight":
            ignore.add(new_name)
        yield text_name(name), tensor
        return
    if spec["group_size"] != 128:
        raise ValueError(f"Unsupported group size in {module}")
    consumed[module].add(suffix)
    if spec.get("type") != "int8_experts":
        if suffix not in ("weight", "scale"):
            raise ValueError(f"Unexpected quantized tensor {name}")
        yield from projection(new_name, tensor, suffix, (spec["out_features"], spec["in_features"]))
        return

    if suffix not in ("gate_up_proj", "gate_up_scale", "down_proj", "down_scale"):
        raise ValueError(f"Unknown fused expert tensor {name}")
    if tensor.ndim != 3 or tensor.shape[0] != spec["num_experts"]:
        raise ValueError(f"Invalid expert bank {name}: {tensor.shape}")
    h, m = spec["hidden_size"], spec["intermediate_size"]
    kind = "scale" if suffix.endswith("scale") else "weight"
    for i, expert in enumerate(tensor.unbind(0)):
        prefix = f"{new_name}.{i}."
        if suffix.startswith("gate_up"):
            gate, up = expert.chunk(2, dim=0)
            yield from projection(prefix + "gate_proj", gate, kind, (m, h))
            yield from projection(prefix + "up_proj", up, kind, (m, h))
        else:
            yield from projection(prefix + "down_proj", expert, kind, (h, m))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def convert(source, dest):
    if sys.byteorder != "little":
        raise RuntimeError("Compressed-tensors INT32 packing requires little-endian storage")
    spec = json.loads((source / "quantization.json").read_text())
    if spec["format"] != "infer_opt.int8" or spec.get("tied"):
        raise ValueError("Expected an untied infer_opt.int8 checkpoint")
    raw = json.loads((source / "config.json").read_text())
    architectures = {"qwen3_5": "Qwen3_5ForCausalLM", "qwen3_5_moe": "Qwen3_5MoeForCausalLM"}
    if raw.get("model_type") not in architectures:
        raise ValueError("Expected a Qwen3.5 dense or MoE checkpoint")
    modules = {k: v for k, v in spec["modules"].items() if not k.startswith("mtp.")}
    consumed = {k: set() for k in modules}
    ignore = set()
    shards = sorted(source.glob("model-int8-*.safetensors"))
    if not shards:
        raise ValueError(f"No INT8 weight shards in {source}")
    index, counts = {}, Counter()
    total_bytes = 0
    for i, shard in enumerate(shards, 1):
        filename = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        weights = {}
        with safe_open(shard, framework="pt", device="cpu") as fd:
            for name in fd.keys():
                if name.startswith("mtp."):
                    counts["excluded_mtp_tensors"] += 1
                    continue
                tensor = fd.get_tensor(name)
                counts["source_target_tensors"] += 1
                if tensor.dtype == torch.int8:
                    counts["verified_int8_codes"] += tensor.numel()
                elif name.rsplit(".", 1)[0] not in modules:
                    counts[f"passthrough_{str(tensor.dtype).removeprefix('torch.')}_tensors"] += 1
                for out_name, out in convert_tensor(name, tensor, modules, ignore, consumed):
                    if out_name in index:
                        raise ValueError(f"Duplicate output tensor {out_name}")
                    index[out_name] = filename
                    weights[out_name] = out
                    total_bytes += out.numel() * out.element_size()
                    if out_name.endswith(".weight_scale"):
                        counts["copied_bf16_group_scales"] += out.numel()
            if weights:
                save_file(weights, dest / filename, metadata={"format": "pt"})
        del weights
        print(f"{i}/{len(shards)} source shards converted", flush=True)
    for name, module in modules.items():
        expected = ({"gate_up_proj", "down_proj", "gate_up_scale", "down_scale"}
                    if module.get("type") == "int8_experts" else {"weight", "scale"})
        if consumed[name] != expected:
            raise ValueError(f"Missing quantized tensors in {name}: {expected - consumed[name]}")
    config = raw["text_config"].copy()
    config.update(architectures=[architectures[raw["model_type"]]], tie_word_embeddings=raw["tie_word_embeddings"],
                  mtp_num_hidden_layers=0)
    scheme = dict(num_bits=8, type="int", strategy="group", group_size=128, symmetric=True, dynamic=False)
    config["quantization_config"] = dict(
        quant_method="compressed-tensors", quantization_status="compressed", format="pack-quantized",
        config_groups={"group_0": {"targets": ["Linear"], "weights": scheme, "input_activations": None}},
        ignore=sorted(ignore),
    )
    write_json(dest / "config.json", config)
    write_json(dest / "model.safetensors.index.json", {"metadata": {"total_size": total_bytes}, "weight_map": index})
    for name in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja",
                 "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "LICENSE"]:
        if (source / name).is_file():
            shutil.copyfile(source / name, dest / name)
    counts["output_tensors"] = len(index)
    counts["output_tensor_bytes"] = total_bytes
    write_json(dest / "repack.json", dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        stage = Path(staging) / "model"
        stage.mkdir()
        convert(args.source, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
