import pickle
from math import ceil
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


def _to_device(values, dtype):
    return torch.tensor(values, device="cpu", dtype=dtype, pin_memory=True).cuda(non_blocking=True)


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        if config.is_qwen35:
            from nanovllm.models.qwen35_moe import Qwen35Runtime

            self.model = Qwen35Runtime(config.model, fused_dense_int8=config.fused_dense_int8)
            if config.compile_cudagraph:
                from torch._dynamo.utils import counters
                from torch._inductor import metrics

                graphs = counters["stats"]["unique_graphs"]
                kernels = metrics.generated_kernel_count
                self.model.prepare_compiled(config.max_num_batched_tokens, config.max_num_seqs)
                self.model_compilation = dict(
                    dynamo_unique_graphs=counters["stats"]["unique_graphs"] - graphs,
                    inductor_generated_kernels=metrics.generated_kernel_count - kernels,
                )
                if not self.model_compilation["dynamo_unique_graphs"]:
                    raise RuntimeError("Qwen3.5 graph preparation did not compile the model FFN")
            # Profile with as many simultaneous recurrent states as can possibly fit.
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            budget = free - int(total * (1 - config.gpu_memory_utilization))
            config.num_state_slots, _ = self.hybrid_capacity(budget, config.max_num_seqs)
            self.model.allocate_states(config.num_state_slots)
        else:
            self.model = Qwen3ForCausalLM(hf_config)
            load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager and not config.is_qwen35:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager and not self.config.is_qwen35:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        limit = self.config.num_state_slots if self.config.is_qwen35 else self.config.max_num_seqs
        num_seqs = min(max_num_batched_tokens // seq_len, limit)
        batch_sizes = [num_seqs]
        if self.config.is_qwen35:
            # Many short prefills exercise the per-request logits, sampler, and GDN scratch.
            short_batch = min(max_num_batched_tokens, limit)
            if short_batch > num_seqs:
                batch_sizes.append(short_batch)
        for size in batch_sizes:
            length = min(max_num_batched_tokens // size, seq_len)
            seqs = [Sequence([0] * length) for _ in range(size)]
            for index, seq in enumerate(seqs):
                seq.num_scheduled_tokens = length
                if self.config.is_qwen35:
                    seq.state_slot = index
            self.run(seqs, True)
        torch.cuda.empty_cache()

    def kv_block_bytes(self):
        config = self.config.hf_config
        heads = config.num_key_value_heads // self.world_size
        dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        layers = self.model.num_full_layers if self.config.is_qwen35 else config.num_hidden_layers
        return 2 * layers * self.block_size * heads * dim * config.dtype.itemsize

    def hybrid_capacity(self, budget, slot_limit):
        blocks_per_sequence = ceil(self.config.max_model_len / self.block_size)
        block_bytes = self.kv_block_bytes()
        state_bytes = self.model.state_bytes_per_slot
        if self.config.is_qwen35_moe and self.model.quantized:
            count = budget // (state_bytes + blocks_per_sequence * block_bytes)
        else:
            # One maximum-length request must always fit. Other slots can share the
            # remaining paged KV pool according to their actual prompt/output limits.
            count = (budget - (blocks_per_sequence - 1) * block_bytes) // (state_bytes + block_bytes)
        count = min(slot_limit, count)
        if count < 1:
            raise RuntimeError("Insufficient GPU cache budget for one Qwen3.5 sequence")
        blocks = min(count * blocks_per_sequence, (budget - count * state_bytes) // block_bytes)
        return count, blocks

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        available = int(total * config.gpu_memory_utilization - used - peak + current)
        layers = hf_config.num_hidden_layers
        if config.is_qwen35:
            layers = self.model.num_full_layers
            # The profiling pool is still resident and is part of the final cache budget.
            available += config.num_state_slots * self.model.state_bytes_per_slot
            slots, blocks = self.hybrid_capacity(available, config.num_state_slots)
            if slots < config.num_state_slots:
                self.model.allocate_states(0)
                self.model.allocate_states(slots)
            config.num_state_slots = slots
            config.num_kvcache_blocks = blocks
        else:
            config.num_kvcache_blocks = available // self.kv_block_bytes()
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
        assert layer_id == layers

    def state_context(self, seqs, is_prefill):
        if not self.config.is_qwen35:
            return {}
        return dict(
            state_slots=_to_device([seq.state_slot for seq in seqs], torch.int32),
            state_reset_mask=_to_device([is_prefill and seq.num_cached_tokens == 0 for seq in seqs], torch.bool),
            prefill_lengths=tuple(seq.num_scheduled_tokens for seq in seqs) if is_prefill else (),
        )

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = _to_device(block_tables, torch.int32)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = _to_device(input_ids, torch.int64)
        positions = _to_device(positions, torch.int64)
        cu_seqlens_q = _to_device(cu_seqlens_q, torch.int32)
        cu_seqlens_k = _to_device(cu_seqlens_k, torch.int32)
        slot_mapping = _to_device(slot_mapping, torch.int32)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables,
                    **self.state_context(seqs, True))
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = _to_device(input_ids, torch.int64)
        positions = _to_device(positions, torch.int64)
        slot_mapping = _to_device(slot_mapping, torch.int32)
        context_lens = _to_device(context_lens, torch.int32)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables,
                    **self.state_context(seqs, False))
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = _to_device(temperatures, torch.float32)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if self.config.is_qwen35 or is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
