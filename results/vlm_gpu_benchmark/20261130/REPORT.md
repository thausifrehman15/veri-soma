# Full CUDA VLM benchmark — 2026-11-30

Qwen3-VL-2B Q8_0 with FP16 mmproj and the existing llama.cpp `48ac7369` runtime. Six saved JPEGs, three measurements per image, 18 timed requests. Startup and the first warmup are excluded.

## GPU verification

- Backend logs confirm **29/29 language model layers on GPU**, CUDA0 KV cache, Flash Attention enabled, and the vision backend on CUDA0.
- Tegrastats: 232 samples; peak GPU utilization 99%; 198 samples show GPU activity. Peak is not sustained utilization.
- Power mode was already MAXN_SUPER; this test did not change power mode, clocks, drivers or live configuration.
- This is GPU model inference, not an all-GPU capture/transport pipeline. JPEG parsing, text tokenization, grammar/sampling, HTTP and Python control may use CPU.

## Per-image medians

| Scene | HTTP request | JPEG available to parsed result | Inclusive input/prefill | Decode | Output tokens | Nonempty replies |
|---|---:|---:|---:|---:|---|---:|
| Door | 1.780 s | 1.780 s | 0.801 s | 0.923 s | [30, 30, 30] | 3/3 |
| Table scene — missed target / empty output | 0.895 s | 0.895 s | 0.798 s | 0.028 s | [2, 2, 2] | 0/3 |
| Cabinet scene — empty output | 0.885 s | 0.886 s | 0.800 s | 0.028 s | [2, 2, 2] | 0/3 |
| Fridge and edge chair | 2.565 s | 2.566 s | 0.827 s | 1.682 s | [57, 57, 57] | 3/3 |
| Several chairs and table | 4.089 s | 4.090 s | 0.815 s | 3.203 s | [114, 114, 114] | 3/3 |
| Person and chair | 3.260 s | 3.261 s | 0.805 s | 2.392 s | [86, 86, 86] | 3/3 |

Input/prefill includes vision processing and text/image prefill; its log-derived subintervals overlap and must not be added again. Camera reception, image age and drawing/display are not included. JPEG-to-result includes client preparation and response parsing.

## Interpretation

- All 18 responses passed format validation; this is not a detection-accuracy score. The empty table output is a missed target, not successful fast recognition.
- Runtime results still contain known grounding limitations, including missed targets and possible duplicate boxes. No manually labeled accuracy test was performed in this run.
- This full VLM run does **not** insert the DeepStream frontend. The HTTP boundary sends original JPEG bytes and does not accept the preceding benchmark’s NVMM/CUDA tensors directly. No zero-copy integration or end-to-end DeepStream speedup is claimed.
- Earlier runs already used CUDA. Differences from the November 25 timings cannot be attributed to newly enabling GPU; temperature, power/clocks and run order were not controlled against that earlier session.
- The temporary server and telemetry process were stopped. Saved input hashes and the live configuration were unchanged.

## Raw evidence

[Observations](observations.json) · [Command](command.json) · [GPU placement and activity](gpu_verification.json)

Robot evidence: `/home/unitree/VLM_Go2/runtime/vlm_gpu_benchmark/20261130T132906_cuda/`.
