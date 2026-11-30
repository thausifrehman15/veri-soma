# Saved-image CUDA VLM benchmark

On the Go2, from `/home/unitree/VLM_Go2`:

```bash
python3 -B tools/model_comparison/vlm_gpu_benchmark.py \
  --output "runtime/vlm_gpu_benchmark/$(date -u +%Y%m%dT%H%M%S)_cuda" --repeats 3
```

The tool uses the existing `llama_cpp_48ac7369` engine, Qwen3-VL-2B Q8_0 and FP16
mmproj. It refuses to start if another llama-server is running. It listens only
on a random loopback port and stops its own model/telemetry processes afterward.
It does not open the camera or send movement commands. Results, CUDA caches and
temporary files stay in the supplied VLM runtime folder. No power, driver or
normal live-entry changes are made.

Language layers and vision inference are explicitly placed on CUDA0; all-layer
offload and vision CUDA startup evidence are required before timing. This does
not move JPEG parsing, tokenization, sampling/grammar or HTTP/Python control
entirely onto GPU. The input is an original JPEG HTTP request, not a DeepStream
GPU tensor; the DeepStream frontend is not inserted by this tool.

Six saved JPEGs are measured three times, with startup and the first warmup
excluded. The tool records request time, JPEG-to-parsed-result time, inclusive
prompt time, Decode, output tokens, raw responses, CUDA evidence and tegrastats.
Empty outputs are retained and marked; they are not successful fast detections.

2026-11-30 medians: door 1.780 s, fridge/edge-chair 2.565 s, person/chair 3.260 s,
several-chairs/table 4.089 s. Two other inputs returned empty results. All 18
responses passed format validation; detection accuracy was not scored. Full
report: `results/vlm_gpu_benchmark/20261130/REPORT.md`.

To compare the retained object JSON against the current compact arrays, add
`--profiles light_four array_four` and use a new output directory. This produces
36 requests for six images and three repetitions per profile, alternating profile
order. The compact prompt includes a layout example and explicit exclusions for
cabinets and posters; predicted objects/boxes can change and must be compared.
Report paired runs with `summarize_compact_array.py` and inspect the saved paired
images before interpreting latency gains. The live 2B default is now `array_four`;
the standalone benchmark default remains `light_four` as the retained baseline.

## Q4 / Q8 with FP16 vision

`--quantization Q4_K_M --profiles array_four` selects Q4 language weights while
keeping the same FP16 mmproj and request settings. The default benchmark remains
Q8_0. To compare both precisions with balanced pass order:

```bash
bash tools/model_comparison/run_quantization_compare.sh
```

This runs Q8 → Q4 → Q4 → Q8, with six saved JPEGs twice in each pass (48 timed
requests plus warmups). Each pass starts and stops its own server; no camera,
live process or robot motion is started. Reports stay in a new
`runtime/vlm_gpu_benchmark/*_q8_q4_*/` folder. Copy the four pass folders and run
`summarize_quantization.py RUN --output results/quantization_comparison/DATE`
to generate timings, raw evidence and private paired images. Compare output
tokens, instances, false positives and box changes before selecting a precision.

Independent live Q4 entry: `bash live_vlm/run_qwen3_q4.sh`. The existing
`run_qwen3_candidate.sh` stays on Q8 by default; both use the same FP16 vision file.

## Numeric class IDs

Compare `--profiles array_four id_array_four --quantization Q8_0` using three
repetitions and a fresh output directory. The numeric profile uses
`0=door, 1=table, 2=chair, 3=person`, preserves 0..1000 coordinates and maps back
to the existing detection interface. The raw list of one object is nested:
`[[2,100,200,500,800]]`. Grammar and parsing reject unknown/noninteger IDs.
Use `summarize_compact_array.py RUN --output results/compact_array/DATE_numeric_ids
--profiles array_four id_array_four` to generate comparisons. Check actual token
counts and predictions; shorter character strings need not mean fewer tokens or
faster complete detection. Independent live entry: `bash live_vlm/run_qwen3_ids.sh`.

## Streaming first-box validation

```bash
python3 -B tools/model_comparison/benchmark_streaming.py \
  --output "runtime/stream_validation/$(date -u +%Y%m%dT%H%M%S)_gpu"
```

This compares blocking and SSE streaming on three saved JPEGs, twice each (12
timed replies plus two excluded warmups). It uses Q8_0, FP16 vision, array_four,
the candidate CUDA engine and unchanged generation settings. It records every
whole-box callback, matched-JPEG publication, final raw output and GPU evidence.
It does not open the camera, measure browser paint time or stop another service.
It closes its own model on completion. Live workers now stream by default; this
older `vlm_gpu_benchmark.py` tool remains a blocking completion-time benchmark.
