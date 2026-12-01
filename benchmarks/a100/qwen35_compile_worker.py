"""Select the compile-capable Qwen3.5 implementation shipped in vLLM 0.34.0."""

from dataclasses import asdict

from vllm import ModelRegistry


MODEL_MODULE = "vllm.model_executor.models.qwen3_5"
MODEL_CLASSES = ("Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM")

# Imported in the benchmark driver and by vLLM's worker extension loader
# before each worker constructs its model. Keep the HF architecture unchanged.
for model_class in (*MODEL_CLASSES, "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"):
    ModelRegistry.register_model(model_class, f"{MODEL_MODULE}:{model_class}")


class Qwen35CompileWorker:
    def benchmark_qwen35_model_info(self):
        from vllm.compilation.counter import compilation_counter

        model = self.get_model()
        classes = {(cls.__module__, cls.__name__) for module in model.modules()
                   for cls in type(module).__mro__}
        model_class = next((name for name in MODEL_CLASSES if (MODEL_MODULE, name) in classes), None)
        if model_class is None or (MODEL_MODULE, "Qwen3_5Model") not in classes:
            raise RuntimeError(f"The worker did not load a compile-capable model from {MODEL_MODULE}")
        return dict(model_class=f"{MODEL_MODULE}.{model_class}",
                    backbone_class=f"{MODEL_MODULE}.Qwen3_5Model",
                    compilation_counter=asdict(compilation_counter))
