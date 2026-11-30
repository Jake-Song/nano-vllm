"""Select the compile-capable Qwen3.5 implementation shipped in vLLM 0.34.0."""

from dataclasses import asdict

from vllm import ModelRegistry


MODEL_MODULE = "vllm.model_executor.models.qwen3_5"
MODEL_CLASS = "Qwen3_5MoeForCausalLM"

# Imported in the benchmark driver and by vLLM's worker extension loader
# before each worker constructs its model. Keep the HF architecture unchanged.
ModelRegistry.register_model(MODEL_CLASS, f"{MODEL_MODULE}:{MODEL_CLASS}")


class Qwen35CompileWorker:
    def benchmark_qwen35_model_info(self):
        from vllm.compilation.counter import compilation_counter

        model = self.get_model()
        classes = {(cls.__module__, cls.__name__) for module in model.modules()
                   for cls in type(module).__mro__}
        for name in (MODEL_CLASS, "Qwen3_5Model"):
            if (MODEL_MODULE, name) not in classes:
                raise RuntimeError(f"The worker did not load {MODEL_MODULE}.{name}")
        return dict(model_class=f"{MODEL_MODULE}.{MODEL_CLASS}",
                    backbone_class=f"{MODEL_MODULE}.Qwen3_5Model",
                    compilation_counter=asdict(compilation_counter))
