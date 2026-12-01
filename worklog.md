# Qwen3.5-35B-A3B INT8 배치 추론 벤치마크

## 2026-12-01 · A100 PCIe 80GB 단일 GPU, eager 기준 측정

체크포인트는 `Jakemu/Qwen3.5-35B-A3B-int8-g128-mtp`의 리비전 `331d7db90ac4b9768c3f4a7bcd64d3b29bb9d388`이다. 텍스트 생성에 W8A16 group-128 가중치를 사용하고 MTP를 껐다.

**vLLM 0.34.0의 출력 처리량은 1,616.26 tok/s로 nano-vLLM의 1.67배(+66.8%)였다.** 아래 처리량과 지연은 각 회차 통계의 중앙값이며 VRAM은 3회 중 최대값이다. TTFT에는 256개 요청을 일괄 제출한 뒤 각 요청이 첫 토큰을 받을 때까지의 대기 시간이 포함된다.

| 엔진 | 출력 tok/s | 요청/s | TTFT p50 / p95 (초) | TPOT p50 / p95 (ms) | 최대 VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| nano-vLLM | 968.78 | 1.85 | 7.59 / 13.98 | 135.60 / 189.83 | 72,663 |
| vLLM 0.34.0 | 1,616.26 | 3.09 | 5.20 / 10.61 | 78.02 / 100.24 | 72,505 |

### 측정 조건

- 256개 요청을 동시에 제출한다. 각 요청의 입력·출력 길이는 100–1,024토큰, 시드는 0, temperature는 0.6이며 EOS는 무시한다.
- 워밍업을 마친 뒤 동일한 입력 142,827토큰과 출력 133,966토큰으로 3회 측정한다. 처리량에는 요청 제출, prefill, decode가 포함된다.
- TP 1, eager 실행, 문맥 길이 4,096, 스텝당 최대 2,048토큰·256개 요청, GPU 메모리 사용 한도 90%를 적용한다.
- 워크로드 SHA-256은 `199c6f016a1bff739fe399ef430e2e67b723ccc922222a34259e5aaa10a10243`이다.

### nano-vLLM 실측

| 회차 | 시간 (초) | 출력 tok/s | 입력+출력 tok/s | 요청/s | 최대 VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 150.62 | 889.45 | 1,837.73 | 1.70 | 72,663 |
| 2 | 137.02 | 977.73 | 2,020.12 | 1.87 | 72,663 |
| 3 | 138.28 | 968.78 | 2,001.64 | 1.85 | 72,663 |

출력 처리량 중앙값은 **968.78 tok/s**였다. 실제 최대 decode 배치는 256개였다. 단일·혼합·순서 변경 배치에서 검증한 45개 위치 모두 infer-opt 기준 top-1 토큰과 일치했다. [nano-vLLM 원시 측정 및 검증 결과](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off.json)

### vLLM 실행 방법

공식 `vllm/vllm-openai:v0.34.0` 이미지에서 원본 INT8 코드를 `compressed-tensors`의 W8A16 형식으로 패킹한다. 그룹당 128개 입력 채널과 원래 BF16 스케일을 유지한다. 각 전문가의 gate/up 행렬을 나누고, 사용하지 않는 MTP 헤드를 제외한 텍스트 모델을 로드한다. [체크포인트 변환 코드](benchmarks/a100/repack_qwen35.py)

```bash
python benchmarks/a100/repack_qwen35.py --source "$checkpoint" --output repacked
python bench.py --engine vllm --model repacked --enforce-eager \
  --qwen35-reference benchmarks/a100/qwen35-reference-tokens.json \
  --num-seqs 256 --max-num-seqs 256 --max-num-batched-tokens 2048 --repeat 3 \
  --output vllm-bench.json
```

실행 로그에서 양자화된 선형층은 `MarlinLinearKernel`, 라우팅된 전문가의 행렬곱은 `MarlinExperts`가 처리했다. 후자는 vLLM의 `moe_wna16_marlin_gemm` CUDA 연산을 호출한다. CUDA 소스는 원본 Marlin과 Neural Magic의 수정 사항을 명시한다. [vLLM 전문가 클래스](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py) · [CUDA 구현](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/moe/marlin_moe_wna16/ops.cu)

원본 샤드 22개의 해시를 확인하고, 변환한 INT8 코드 33,617,346,560개를 원본과 대조했다. BF16 그룹 스케일 262,635,520개와 비양자화 파라미터의 원래 자료형도 보존했다. 로드 시 vLLM은 30개 Gated DeltaNet 정규화 가중치를 FP32에서 BF16으로 변환했다. 두 엔진의 recurrent state는 모두 FP32였다. 동일한 4개 프롬프트에서 vLLM의 top-1 토큰은 고정된 참조 이력 15개 위치 모두에서 infer-opt와 일치했다.

두 실행은 같은 모델의 GPU를 사용한 별도 Vast.ai 인스턴스에서 진행했다. nano-vLLM은 PyTorch 2.8.0·CUDA 12.8·Triton 3.6.0, vLLM은 PyTorch 2.14.0·CUDA 13.0·Triton 3.8.0이었다. 처리량에는 각 엔진의 스케줄링·샘플링·커널 실행이 모두 포함된다.

### vLLM 실측

| 회차 | 시간 (초) | 출력 tok/s | 입력+출력 tok/s | 요청/s | 최대 VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 82.89 | 1,616.26 | 3,339.43 | 3.09 | 72,505 |
| 2 | 80.78 | 1,658.31 | 3,426.31 | 3.17 | 72,505 |
| 3 | 83.77 | 1,599.16 | 3,304.10 | 3.06 | 72,505 |

매회 두 엔진 모두 256개 요청을 완료했다. vLLM은 한 엔진 스텝에서 최대 256개 요청에 후속 토큰을 반환했다. 입력·출력 합계와 워크로드 해시가 nano-vLLM 결과와 일치했다. [vLLM 원시 측정 및 검증 결과](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-vllm.json)

로컬에 회수한 표준 출력은 각 실행 로그에서 볼 수 있다. [vLLM 로그](/tmp/vllm-a100/bench.log) · [nano-vLLM 로그](/tmp/nano-vast-results/bench.log)

## 2026-12-01 · prefill 및 decode 컴파일과 CUDA Graph

동일한 A100 PCIe 80GB 한 대에서 두 엔진을 순차 실행했다. 체크포인트, MTP off, 입력 토큰 ID, 출력 길이, seed, TP, 스케줄러 한도와 메모리 사용 한도는 위 eager 측정과 같다. 출력 tok/s의 분모에는 prefill과 decode가 모두 포함되며, 초기 컴파일·그래프 캡처·워밍업은 제외했다.

| 엔진 | Prefill | Decode |
|---|---|---|
| nano-vLLM | 40개 층의 FFN을 Inductor로 컴파일하고 토큰 수별 부분 그래프로 재생 | 동일한 FFN 그래프를 decode 배치에도 재생 |
| vLLM | Inductor와 `FULL_AND_PIECEWISE`의 부분 그래프 사용 | 균일한 decode 배치에 전체 그래프 사용 |

nano-vLLM의 캡처 범위에는 attention 이후의 residual, RMSNorm, 라우팅, INT8 routed/shared expert 연산이 포함된다. Attention, KV 기록, Gated DeltaNet 상태 갱신은 그래프 밖에서 실행한다. 토큰 수를 버킷에 맞춰 패딩하는 범위는 FFN에 한정한다. [nano-vLLM 그래프 구현](nanovllm/layers/qwen35_ffn_graph.py)

두 엔진 모두 `vllm/vllm-openai:v0.34.0` 이미지의 PyTorch 2.14.0, CUDA 13.0, Triton 3.8.0에서 실행했다. 이 이미지에서 nano-vLLM은 vLLM에 포함된 FlashAttention 2를 사용했다. nano-vLLM eager도 같은 라이브러리와 attention 경로에서 다시 측정했다. 컴파일 실행에는 nano-vLLM 기본 샘플러의 컴파일도 포함된다.

vLLM 0.34.0의 기본 NVIDIA Qwen3.5 구현은 eager 커널과 breakable CUDA Graph를 사용한다. 실제 Inductor 컴파일을 측정하기 위해 같은 vLLM 패키지에 포함된 `vllm.model_executor.models.qwen3_5.Qwen3_5MoeForCausalLM`을 선택했다. vLLM eager 대조군도 같은 클래스를 사용했다. 두 실행 모두 양자화된 선형층은 `MarlinLinearKernel`, MoE 전문가는 `MarlinExperts`를 사용했다. [vLLM 0.34.0의 하드웨어별 모델 선택](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/qwen3_5/__init__.py) · [워커 검증 코드](benchmarks/a100/qwen35_compile_worker.py)

```bash
common=(--num-seqs 256 --max-num-seqs 256 --max-num-batched-tokens 2048 --repeat 3)
python benchmarks/a100/validate_qwen35.py --model "$checkpoint" --compile-cudagraph \
  --output nano-validation.json
python bench.py --engine nano-vllm --model "$checkpoint" --compile-cudagraph \
  "${common[@]}" --output nano-bench.json
TORCH_COMPILE_DISABLE=1 python bench.py --engine nano-vllm --model "$checkpoint" \
  --enforce-eager "${common[@]}" --output nano-eager-matched.json
VLLM_USE_BREAKABLE_CUDAGRAPH=0 python bench.py --engine vllm --model repacked \
  --compile-cudagraph --qwen35-reference benchmarks/a100/qwen35-reference-tokens.json \
  "${common[@]}" --output vllm-bench.json
VLLM_USE_BREAKABLE_CUDAGRAPH=0 python bench.py --engine vllm --model repacked --enforce-eager \
  --vllm-qwen35-model compile-capable --qwen35-reference benchmarks/a100/qwen35-reference-tokens.json \
  "${common[@]}" --output vllm-eager-matched.json
```

### 측정 결과

네 조건 모두 같은 A100 PCIe 80GB에서 실행했다. vLLM 0.34.0의 두 조건은 공식 패키지에 포함된 동일한 torch.compile 지원 Qwen3.5 클래스를 사용했다. 출력 처리량은 매회 133,966토큰을 생성하는 데 걸린 시간으로 계산했다. 지연은 각 회차 p50·p95의 중앙값이며 VRAM은 세 회차의 최대값이다.

| 엔진 | 1회 / 2회 / 3회 출력 tok/s | 중앙값 tok/s | TTFT p50 / p95 (초) | TPOT p50 / p95 (ms) | 최대 VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| nano-vLLM eager | 811.62 / 916.27 / 893.94 | 893.94 | 8.20 / 15.05 | 146.30 / 201.33 | 72,795 |
| nano-vLLM 컴파일 | 1,390.33 / 1,402.62 / 1,392.70 | 1,392.70 | 6.41 / 11.93 | 109.15 / 165.54 | 72,571 |
| vLLM eager | 1,346.68 / 1,368.09 / 1,342.61 | 1,346.68 | 5.77 / 11.64 | 92.81 / 114.20 | 72,505 |
| vLLM 컴파일 | 2,922.43 / 2,892.46 / 2,903.07 | 2,903.07 | 5.19 / 10.56 | 53.51 / 86.74 | 80,641 |

컴파일 실행에서 vLLM의 처리량은 nano-vLLM의 **2.08배**였다. 같은 엔진·모델 구현의 eager 대비 처리량 변화는 nano-vLLM +55.8%, vLLM +115.6%였다.

nano-vLLM은 Dynamo 그래프 8개를 컴파일하고 FFN CUDA 그래프 320개를 캡처했다. 회차마다 40개 층을 합쳐 prefill에서 3,360회, decode에서 40,920회 재생했다. vLLM의 prefill 포함 PIECEWISE 디스패치는 75 / 75 / 76스텝, FULL decode 디스패치는 매회 1,022스텝이었다.

참조 top-1 일치는 nano-vLLM 45/45, vLLM 15/15였다. nano-vLLM의 최대 KL은 0.017925, vLLM이 선택한 top-1 토큰과 참조 토큰 사이의 동일 분포 내 로그확률 차이는 0이었다.

이전 vLLM eager 측정은 다른 A100 PCIe 80GB 인스턴스에서 NVIDIA 기본 Qwen3.5 클래스로 진행했고 출력 처리량 중앙값은 1,616.26 tok/s였다. [기존 vLLM eager 결과](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-vllm.json)

[nano-vLLM 동일 환경 eager](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-nano-eager-matched.json) · [nano-vLLM 컴파일](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-nano-compiled.json) · [vLLM 동일 클래스 eager](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-vllm-eager-matched.json) · [vLLM 컴파일](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-vllm-compiled.json)

로컬 로그는 다음 경로에서 읽을 수 있다. [통합 로그](/tmp/graph-a100/live.log) · [nano-vLLM 컴파일](/tmp/graph-a100/nano-bench.log) · [vLLM 컴파일](/tmp/graph-a100/bench.log) · [nano-vLLM eager](/tmp/graph-a100/nano-eager-matched.log) · [vLLM eager](/tmp/graph-a100/vllm-eager-matched.log)

결과 회수 후 Vast.ai 인스턴스 `63351973`의 상태가 `stopped`인 것을 확인했다. 190GB 볼륨은 보관했다.

### 두 엔진의 성능 차이

동일 환경의 네 실행을 대조했다. 256개 요청을 모두 마치는 데 걸린 시간의 중앙값은 eager에서 nano-vLLM 149.86초, vLLM 99.48초였고, 컴파일·그래프 적용 후에는 각각 96.19초, 46.15초였다. vLLM의 처리량 우위는 1.51배에서 2.08배로 커졌지만, 절대 시간 차이는 50.38초와 50.05초로 비슷했다. 그래프를 켜기 전부터 두 엔진의 실행 경로에 큰 성능 차이가 있었다.

컴파일 측정 3회의 요청 768개를 합산한 평균이다. 첫 토큰 이후 시간은 요청별 완료 시간에서 첫 토큰까지 걸린 시간을 뺀 값이다. 다른 요청의 prefill과 배치 대기도 포함한다. [지연 측정 코드](bench.py#L287)

| 요청당 경과 시간 | nano-vLLM | vLLM | 차이 |
|---|---:|---:|---:|
| 제출 → 첫 토큰 | 6.32초 | 5.30초 | 1.03초 |
| 첫 토큰 → 마지막 토큰 | 54.49초 | 26.57초 | 27.92초 |
| 제출 → 완료 | 60.81초 | 31.87초 | 28.95초 |

평균 요청 완료 시간 격차의 **96.5%가 첫 토큰 이후**에 발생했다. nano-vLLM은 84개 prefill 스텝을 우선 처리한 뒤 1,023개 decode 스텝을 실행했다. vLLM은 75~76개 prefill·혼합 스텝에서 후속 토큰 약 9,900개도 처리했고, 별도로 1,022개의 전체 그래프 decode 스텝을 실행했다. 두 엔진에서 모두 매회 133,966개의 출력 토큰을 확인했다. [nano-vLLM 스케줄러](nanovllm/engine/scheduler.py#L33) · [vLLM 회차별 디스패치](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-vllm-compiled.json)

1. **배치가 큰 decode에서 nano-vLLM은 attention 가중치를 반복해서 BF16으로 변환한다.** 사용한 infer-opt의 group-128 dense 선형층은 CUDA 입력이 8행을 넘으면 가중치에 스케일을 곱해 BF16 행렬을 만든 뒤 `F.linear`를 호출한다. 측정된 decode 스텝 1,023개 중 984개가 이 조건이었다. 체크포인트에서 그래프 밖의 양자화된 투영은 Gated DeltaNet 30개 층의 qkv·z·out 90개와 full attention 10개 층의 q·k·v·o 40개다. 행렬 원소 수 합계는 1,279,262,720개로, BF16 변환 결과의 논리적 크기는 스텝당 2.38 GiB, 해당 984스텝에서 2.29 TiB다. 이 수치는 텐서 크기를 합산한 값이며 실제 HBM 트래픽과 소요 시간은 측정하지 않았다. vLLM은 이 선형층에 패킹된 W8A16 가중치를 읽는 `MarlinLinearKernel`을 사용한다. 라우팅된 MoE 전문가에서는 별도로 nano-vLLM이 infer-opt의 Triton 커널을, vLLM이 `MarlinExperts`를 사용한다. [infer-opt 선형층](https://github.com/Jake-Song/infer-opt/blob/1b10044b51af7dd3268fe7b527e5be525db72261/infer_opt/quant.py#L77-L98) · [체크포인트 가중치 명세](https://huggingface.co/Jakemu/Qwen3.5-35B-A3B-int8-g128-mtp/blob/331d7db90ac4b9768c3f4a7bcd64d3b29bb9d388/quantization.json) · [vLLM 커널 선택 로그](/tmp/graph-a100/bench.log)
2. **그래프 재생 범위가 다르다.** nano-vLLM은 decode 한 스텝마다 40개 층의 FFN 그래프를 각각 재생한다. 층마다 입력 버퍼 두 개를 복사하고, attention·Gated DeltaNet·상태 갱신은 그래프 밖에서 실행한다. vLLM은 균일한 decode 배치에서 모델 본체를 전체 그래프로 재생한다. 모델 구현도 Q/K/V와 Gated DeltaNet의 qkv+z, b+a 투영을 묶는다. 이 차이는 CPU의 반복 호출과 개별 연산 실행 비용에 영향을 줄 수 있다. 그래프 재생 횟수는 GPU 커널 개수 또는 시간과 단위가 다르다. [nano-vLLM 그래프 재생](nanovllm/layers/qwen35_ffn_graph.py#L105) · [nano-vLLM attention 경로](nanovllm/models/qwen35_moe.py#L34) · [vLLM의 투영 구성](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3_5.py)
3. **nano-vLLM의 FFN 그래프는 패딩 행까지 처리한다.** 매회 decode에서 층당 유효 행은 133,710개, 그래프에 넣은 행은 182,949개였다. 유효 행 대비 36.8%가 추가됐다. vLLM의 전체 그래프 decode에서는 이 비율이 5.3%였다. 스케줄링 차이를 제거하기 위해 nano-vLLM의 실제 배치 히스토그램에 vLLM의 decode 버킷만 대입하면 140,241행이 된다. 같은 입력을 유지하면서 층당 42,708행, 기존 패딩의 86.7%를 줄일 수 있는 계산이다. 처리량 효과는 별도로 측정해야 한다. [nano-vLLM 배치 히스토그램](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-nano-compiled.json) · [vLLM 그래프 버킷](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-vllm-compiled.json)

개별 원인의 시간 기여도는 현재 엔진 전체 측정만으로 정해지지 않는다. 같은 배치와 그래프 범위를 유지하면서 nano-vLLM의 8행 초과 dense 투영만 fused W8A16 GEMM으로 바꾸는 대조 실험이 반복 가중치 변환의 비용을 가장 직접적으로 검증한다.

## A100 재가동 실험 · attention과 Gated DeltaNet의 W8A16 선형층 교체

Vast.ai 인스턴스 `63351973`을 재가동해 앞선 측정과 같은 체크포인트·A100·라이브러리에서 nano-vLLM을 비교했다. 대조군은 원래 infer-opt 투영을, 실험군은 입력이 9행 이상인 경우에만 vLLM 0.34.0의 dense Marlin W8A16 커널을 사용했다. 교체 대상은 Gated DeltaNet 투영 90개와 full attention 투영 40개다. 1~8행의 기존 GEMV, MoE 전문가, FFN 그래프 버킷과 샘플러는 두 경로에서 같다.

기존 경로는 큰 배치에서 INT8 코드와 그룹 스케일로 전체 BF16 가중치를 만든 뒤 `F.linear`를 호출한다. Marlin 경로는 초기화 때 가중치와 스케일을 한 번 재배열한다. 실행 중에는 타일 단위로 가중치를 복원하고 A100 Tensor Core에서 BF16 입력의 곱을 FP32에 누적한다. 작은 배치에는 기존 경로를 쓰므로 이번 구현은 원래 코드·스케일과 Marlin용 사본을 함께 보관한다. 실험군은 dense GEMM에 Marlin을 사용하고 routed MoE는 계속 infer-opt의 전문가 커널을 사용한다. [nano-vLLM 투영 구현](nanovllm/layers/qwen35_dense_int8.py) · [vLLM CUDA MMA 구현](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/quantization/marlin/marlin_mma.h)

각 전후 비교는 워밍업 후 동일한 256개 요청, 입력 142,827토큰과 출력 133,966토큰으로 3회씩 측정했다. 모델 로딩, 가중치 패킹, 최초 그래프 캡처는 처리량 시간에서 제외했다. 원래 메모리 한도 90%와 슬롯 수를 맞추기 위한 94%를 양쪽에 똑같이 적용했다. 다음 명령은 `PYTHONPATH`에 이 저장소와 고정한 infer-opt 소스가 있는 환경을 기준으로 한다.

```bash
common=(--engine nano-vllm --model "$checkpoint" --compile-cudagraph --num-seqs 256
        --max-num-seqs 256 --max-num-batched-tokens 2048 --repeat 3)
for budget in 0.90 0.94; do
  python bench.py "${common[@]}" --gpu-memory-utilization "$budget" --output "baseline-$budget.json"
  python bench.py "${common[@]}" --gpu-memory-utilization "$budget" --fused-dense-int8 --output "marlin-$budget.json"
done
python benchmarks/a100/validate_qwen35.py --model "$checkpoint" --compile-cudagraph --fused-dense-int8 --output validation.json
python benchmarks/a100/profile_qwen35_dense.py --model "$checkpoint" --output micro.json
```

### 선형층 교체 실측

| 메모리 한도 · 실행 | 슬롯 | Decode 스텝 | 3회 출력 tok/s | 중앙값 tok/s | 전체 시간 (초) | TTFT p50 (초) | TPOT p50 (ms) | 최대 VRAM (MiB) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 90% · 기존 | 256 | 1,023 | 1,351.38 / 1,351.38 / 1,358.50 | 1,351.38 | 99.13 | 6.45 | 109.73 | 72,547 |
| 90% · Marlin | 249 | 1,128 | 1,285.00 / 1,282.15 / 1,284.07 | 1,284.07 | 104.33 | 6.35 | 102.90 | 72,513 |
| 94% · 기존 | 256 | 1,023 | 1,359.19 / 1,366.35 / 1,373.70 | 1,366.35 | 98.05 | 6.43 | 109.60 | 72,547 |
| 94% · Marlin | 256 | 1,023 | 1,378.53 / 1,377.66 / 1,405.52 | 1,378.53 | 97.18 | 6.42 | 101.94 | 73,785 |

같은 스케줄을 확보한 94% 조건에서 Marlin은 회차당 0.87초를 줄여 출력 처리량을 **0.89%** 높였다. 세 회차 모두 decode 배치 히스토그램과 FFN 그래프 재생·패딩 행 수가 일치했다. 회차마다 Marlin을 prefill에서 10,920회, decode에서 127,920회 호출했다. 8행 이하 decode의 5,070회는 원래 투영을 사용했다. 최대 VRAM은 1,238 MiB 늘었다. 90%에서는 7개 요청이 처음부터 함께 들어가지 못해 decode가 105스텝 늘었고, 그중 101스텝은 8행 이하였다. 요청별 TPOT p50은 줄었지만 전체 처리량은 **4.98% 감소**했다.

실제 체크포인트의 130개 행렬에 고정한 합성 BF16 입력을 넣고 선형층을 차례로 호출했다. 호출 묶음 앞뒤의 CUDA 이벤트로 시간을 재고, 워밍업 후 실행 순서를 바꿔 가며 각 경로를 6회 측정했다. 아래 시간은 130회 호출 전체의 중앙값이다.

| 입력 행 | 기존 (ms) | Marlin 옵션 (ms) | 속도비 |
|---:|---:|---:|---:|
| 8 | 16.19 | 16.64 | 0.97배 (모두 기존 GEMV) |
| 9 | 13.62 | 10.23 | 1.33배 |
| 32 | 13.67 | 10.21 | 1.34배 |
| 64 | 13.75 | 10.31 | 1.33배 |
| 128 | 14.63 | 10.30 | 1.42배 |
| 256 | 16.35 | 10.35 | 1.58배 |
| 1,024 | 27.26 | 19.40 | 1.41배 |
| 2,048 | 40.28 | 37.38 | 1.08배 |

독립적인 infer-opt 참조와 대조한 72개 위치 중 71개에서 top-1이 일치했다. 다른 토큰을 선택한 한 위치는 참조 로짓 동점이었고 최대 KL은 0.005548이었다. 9개 요청이 함께 decode하는 두 스텝에서 260개 투영 호출이 실제로 Marlin을 탔다. 실가중치 투영 검사 138개가 모두 통과했고 최대 상대 L2 오차는 0.002720이었다.

기존 vLLM의 컴파일 측정 46.15초와 비교하면, 이번 94% 대조군의 51.90초 격차 중 Marlin 선형층 교체로 줄어든 시간은 약 **1.7%**다. vLLM 수치는 같은 장비의 앞선 실행에서 가져왔다. 3회씩 순차 실행한 결과이므로 0.89%는 이 실행의 관측치다. 이 실험은 dense 투영 교체가 전체 격차에 미치는 순효과를 측정했고, 나머지 차이의 원인별 기여도는 측정하지 않았다. [전후 12회 원시 결과·정확도·마이크로벤치마크](benchmarks/a100/qwen35-35b-a3b-int8-g128-mtp-off-dense-ablation.json) · [통합 로그](/tmp/int8-ablation-a100/live.log)

원시 결과를 회수하고 검증한 뒤 인스턴스 `63351973`을 다시 중지했다. Vast.ai에서 상태 `stopped`와 190GB 볼륨 보관을 확인했다.

이후 사용자 요청으로 인스턴스 `63351973`을 영구 삭제하고 Vast.ai 계정의 인스턴스 목록에서 제거된 것을 확인했다.

## Qwen3.5-27B dense · INT8와 비양자화 BF16

Vast.ai의 같은 NVIDIA A100 PCIe 80GB 한 장에서 nano-vLLM과 vLLM 0.34.0의 텍스트 생성 성능을 측정했다. group-128 W8A16 체크포인트와 그 체크포인트를 만들 때 사용한 공식 BF16 리비전을 비교했다. W8A16에서는 원래 INT8 코드 24,326,963,200개와 BF16 스케일 190,054,400개를 그대로 보존해 vLLM용으로 재배열했다. BF16에서는 두 엔진 모두 원본 체크포인트를 직접 읽었다. 원본 텍스트 가중치에는 BF16 원소 26,895,990,016개와 FP32 원소 8,448개가 있다. [W8A16 리비전](https://huggingface.co/Jakemu/Qwen3.5-27B-int8-g128-mtp/tree/e41d469d00ef99639f592c1cfc5ab6e0a9db75bf) · [공식 BF16 리비전](https://huggingface.co/Qwen/Qwen3.5-27B/tree/fc05daec18b0a78c049392ed2e771dde82bdf654)

네 조합 모두 컴파일과 CUDA 그래프를 켜고 MTP와 prefix caching을 껐다. 시드 0으로 0~10,000 사이의 토큰 ID를 뽑아 만든 합성 요청 256개를 한꺼번에 제출했다. 회차마다 입력 142,827토큰과 출력 133,966토큰을 처리했다. 입력과 출력은 요청당 각각 100~1,024토큰이었다. 동시 요청 한도는 80개, 스텝당 토큰 한도는 2,048개, 최대 컨텍스트는 4,096토큰, GPU 메모리 예산은 90%였다. 샘플링 온도는 0.6이었고 지정된 길이까지 생성했다. 모델 로딩, 컴파일, 그래프 캡처, 워밍업을 마친 뒤 엔진별로 3회 측정했다.

| 가중치 | 엔진 | 3회 출력 tok/s | 중앙값 tok/s | 전체 시간 (초) | TTFT p50 / p95 (초) | TPOT p50 / p95 (ms) | 최대 VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| W8A16 | nano-vLLM | 280.19 / 280.36 / 280.30 | 280.30 | 477.95 | 131.60 / 314.16 | 238.75 / 254.57 | 62,747 |
| W8A16 | vLLM | 745.17 / 744.35 / 744.11 | 744.35 | 179.98 | 60.95 / 137.71 | 98.96 / 113.76 | 72,081 |
| BF16 | nano-vLLM | 453.50 / 448.99 / 454.89 | 453.50 | 295.41 | 80.91 / 188.78 | 140.87 / 155.31 | 72,941 |
| BF16 | vLLM | 730.79 / 729.94 / 730.97 | 730.79 | 183.32 | 56.21 / 127.39 | 89.37 / 99.68 | 72,053 |

전체 시간과 지연 값은 3회 중앙값이다. TTFT는 요청을 제출한 뒤 첫 토큰까지의 시간이며, 256개 요청이 동시에 들어오므로 대기열 시간도 포함한다. TPOT는 요청별로 첫 토큰부터 마지막 토큰까지 측정한 평균 토큰 간격이다. 최대 VRAM은 각 회차의 측정 구간에서 관측한 최댓값이다. 두 정밀도 모두 참조 구현의 다음 토큰과 nano-vLLM은 45/45, vLLM은 15/15 위치에서 일치했다. nano-vLLM의 최대 KL 발산은 W8A16에서 0.00303, BF16에서 0.00368이었다. [W8A16 측정·검증 JSON](benchmarks/a100/qwen35-27b-dense-int8-g128.json) · [BF16 측정·검증 JSON](benchmarks/a100/qwen35-27b-dense-bf16.json)

vLLM의 출력 처리량은 nano-vLLM 대비 W8A16에서 **2.66배**, BF16에서 **1.61배**였다. nano-vLLM은 BF16에서 W8A16보다 **61.8%** 빨랐고, 두 정밀도의 실제 배치 히스토그램과 그래프 패딩이 일치했다. W8A16 경로는 8행을 넘는 배치에서 가중치를 BF16으로 복원한 뒤 선형층을 실행한다. 2,351개 decode 스텝 중 1,958개가 이 경로를 탔다. 그래프 밖의 attention·Gated DeltaNet 투영 208개만 합쳐도 스텝당 복원 행렬의 논리적 크기가 13.44 GiB다. vLLM은 이 가중치에 Marlin을 사용했다. 개별 커널이 차지한 시간과 실제 메모리 전송량은 별도 계측이 필요하다. [infer-opt 가중치 복원 코드](https://github.com/Jake-Song/infer-opt/blob/1b10044b51af7dd3268fe7b527e5be525db72261/infer_opt/quant.py#L68-L98)

nano-vLLM은 64개 층의 FFN을 각각 그래프로 재생했다. 두 정밀도 모두 회차당 decode 2,351스텝 중 1,356스텝에서 요청 80개를 128행으로 패딩했다. 전체 decode FFN의 패딩은 유효 행 대비 **69.6%**였다. vLLM은 균일한 decode에서 모델 전체를 캡처했고, 패딩은 INT8에서 약 **4.1%**, BF16에서 약 **7.9%**였다. vLLM의 BF16 KV 캐시는 매회 100%까지 사용됐고 요청 선점은 각각 27, 26, 26회였다. INT8의 최고 캐시 사용률은 51.1%였다. vLLM의 INT8 처리량 이득 **1.9%**에는 이 캐시 조건 차이도 반영돼 있다.

원시 로그·실행 스크립트·당시 소스·체크포인트 명세 136개 파일의 SHA-256을 로컬에서 검증했다. 공개 가중치는 위의 고정 리비전과 샤드별 해시로 재현할 수 있다. 중단 전에 생성된 eager 기록은 원시 로그에 보존했다. [27B 원시 실험 자료](benchmarks/a100/qwen35-27b-dense-vast-data.tar.gz)

저장소 루트에서 다음 명령으로 BF16의 회차별 로그를 읽을 수 있다.

```bash
tar -xOzf benchmarks/a100/qwen35-27b-dense-vast-data.tar.gz bf16/results/nano-compiled.log | tail -n 16
tar -xOzf benchmarks/a100/qwen35-27b-dense-vast-data.tar.gz bf16/results/vllm-compiled.log | grep '^Trial '
```

재실행에는 아카이브의 W8A16 소스 `nano/` 또는 BF16 소스 `nano-bf16/`와 `infer-opt/`를 사용한다. 컨테이너는 `vllm/vllm-openai:v0.34.0`이며 설치 버전은 아카이브의 `verified-archive-manifest.json`에 있다. 아래 명령의 `native_model`은 해당 원본 체크포인트 디렉터리다. W8A16의 `vllm_model`은 `python benchmarks/a100/repack_qwen35.py --source "$native_model" --output "$vllm_model"`로 만들고, BF16은 `vllm_model=$native_model`로 설정한다.

```bash
cd "$nano_src"
export PYTHONPATH="$nano_src:$infer_opt_src" VLLM_USE_BREAKABLE_CUDAGRAPH=0 OMP_NUM_THREADS=4
out=$(mktemp -d)
common=(--compile-cudagraph --num-seqs 256 --max-num-seqs 80 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.9 --repeat 3)
python benchmarks/a100/validate_qwen35.py --model "$native_model" --compile-cudagraph --output "$out/nano-validation.json" --reference-output "$out/reference.json"
python bench.py --engine vllm --model "$vllm_model" "${common[@]}" --qwen35-reference "$out/reference.json" --output "$out/vllm-compiled.json"
python bench.py --engine nano-vllm --model "$native_model" "${common[@]}" --output "$out/nano-compiled.json"
```

## Qwen3.5-35B-A3B MoE · 비양자화 BF16

이전 MoE INT8 체크포인트가 가리키는 공식 원본 `Qwen/Qwen3.5-35B-A3B`를 사용했다. 40개 층에 각각 256개 routed expert가 있고, 토큰당 8개와 shared expert 1개가 활성화된다. 27B와 같은 Vast.ai A100 PCIe 80GB 한 장에서 텍스트만 생성하고 MTP를 껐다. 두 엔진의 컴파일과 CUDA 그래프를 모두 켰다. [공식 BF16 리비전](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/59d61f3ce65a6d9863b86d2e96597125219dc754) · [기존 INT8 체크포인트의 소스 리비전](https://huggingface.co/Jakemu/Qwen3.5-35B-A3B-int8-g128-mtp/blob/331d7db90ac4b9768c3f4a7bcd64d3b29bb9d388/release_manifest.json)

14개 원본 가중치 샤드의 SHA-256과 인덱스를 대조했다. 텍스트 가중치에는 BF16 원소 34,660,605,888개와 FP32 원소 4,800개가 있다. 27B와 동일한 요청 256개, 입력 142,827토큰, 출력 133,966토큰을 사용했다. 입력 토큰과 목표 출력 길이를 고정했고, 온도 0.6의 샘플링은 엔진별로 수행하므로 생성 이력과 전문가별 부하는 달라질 수 있다. 더 큰 MoE 가중치에 맞춰 두 엔진의 GPU 메모리 예산을 94%로 설정했다. vLLM의 모델 로딩에 64.61 GiB가 들었다.

nano-vLLM은 infer-opt의 라우팅 스케줄과 SwiGLU 및 결과 합산을 재사용하고, BF16 전문가 가중치에는 Triton 그룹 행렬곱을 사용했다. 40개 층의 FFN을 각각 컴파일해 CUDA 그래프로 재생했다. vLLM은 내장 `TritonExperts` 비양자화 경로와 Inductor를 사용했다. 고정한 참조 토큰과 nano-vLLM은 45/45, vLLM은 15/15 위치에서 일치했다. nano-vLLM의 최대 KL 발산은 0.01111이었다. 1·5·80·128행에서 실제 첫 층의 전문가 출력과 참조를 대조한 최대 상대 L2 오차는 0.000772 이하였다. [nano-vLLM의 BF16 전문가 커널](nanovllm/layers/qwen35_bf16_experts.py)

| 동시 요청 상한 | 엔진 | 3회 출력 tok/s | 중앙값 tok/s | 전체 시간 (초) | TTFT p50 / p95 (초) | TPOT p50 / p95 (ms) | 최대 VRAM (MiB) |
|---:|---|---|---:|---:|---:|---:|---:|
| 80 | nano-vLLM | 779.98 / 774.64 / 776.48 | 776.48 | 172.53 | 43.43 / 105.58 | 80.98 / 86.67 | 76,293 |
| 80 | vLLM | 1,464.92 / 1,444.86 / 1,458.00 | 1,458.00 | 91.88 | 29.45 / 67.54 | 39.90 / 41.41 | 76,773 |
| 48 | nano-vLLM | 664.75 / 663.38 / 664.02 | 664.02 | 201.75 | 62.88 / 142.76 | 60.55 / 63.04 | 74,219 |
| 48 | vLLM | 1,277.48 / 1,268.01 / 1,270.20 | 1,270.20 | 105.47 | 36.08 / 82.88 | 35.15 / 35.88 | 76,465 |

상한 80개에서 실측 최대 decode 배치는 nano-vLLM 80개, vLLM 68개였다. vLLM의 KV 캐시가 매회 가득 찼고 요청 선점이 차례로 23, 23, 21회 발생했다. 이 조건에서 vLLM 처리량은 nano-vLLM의 **1.88배**였다. 상한을 48개로 낮추자 두 엔진 모두 매회 실제 배치 48개를 채웠고, vLLM 선점은 세 번 모두 0회였다. 이때 vLLM 처리량은 **1.91배**였고 요청별 토큰 간격 중앙값은 **35.15 ms**였다. nano-vLLM의 같은 지표는 **60.55 ms**였다. [두 동시성 조건의 측정·검증 JSON](benchmarks/a100/qwen35-35b-a3b-bf16.json)

48개를 함께 decode할 때 nano-vLLM은 층별 FFN에 128행 그래프를 재생하고 vLLM은 모델 전체에 48행 그래프를 재생했다. nano-vLLM의 회차당 decode 유효 행은 층당 133,710개, 패딩 포함 행은 351,502개로 162.9%가 추가됐다. vLLM 전체 그래프 decode의 추가 행은 약 2.8%였다. 그래프 범위와 패딩 차이는 실행 기록에서 확인했고, 각각의 처리 시간 기여도는 이 측정에서 분리하지 않았다.

MoE 아카이브에 원시 로그, 엔진별 JSON, 실제 사용한 코드, 가중치 해시와 두 실행 스크립트를 보관했다. 재실행에는 27B와 같은 컨테이너에서 아카이브의 `nano-moe-bf16/`와 `infer-opt/`를 사용한다. 위 재실행 예의 `native_model`과 `vllm_model`을 같은 공식 35B 원본에 맞추고, 참조 검증과 벤치마크에 모두 `--gpu-memory-utilization 0.94`를 지정한다. 벤치마크의 `--max-num-seqs`는 각각 80과 48이었다. [35B 원시 실험 자료](benchmarks/a100/qwen35-35b-a3b-bf16-vast-data.tar.gz)

```bash
tar -xOzf benchmarks/a100/qwen35-35b-a3b-bf16-vast-data.tar.gz moe-bf16/results/nano-matched48.log | grep '^Trial '
tar -xOzf benchmarks/a100/qwen35-35b-a3b-bf16-vast-data.tar.gz moe-bf16/results/vllm-compiled.log | grep '^Trial '
```

27B와 35B의 컴파일 측정 24회 모두 워크로드, 입력·출력 토큰 수, 실제 그래프 재생과 원시 JSON을 로컬에서 대조했다. 27B 아카이브의 136개 파일과 35B 아카이브의 90개 파일을 개별 SHA-256으로 검증했다. 압축 파일 SHA-256은 각각 `b5b200a27098545da39085678f53efa19391efc7a218c761ea76a81dfb18bc3c`와 `7e972f25b7092466bfbca593fc300c801c7b5822d9a4616a2a4ae59a8d466b6b`다. 검증 뒤 Vast.ai 인스턴스 `63429132`와 150GB 인스턴스 디스크를 삭제했다. Vast.ai 계정 목록에서 인스턴스가 제거된 것을 확인했다.
