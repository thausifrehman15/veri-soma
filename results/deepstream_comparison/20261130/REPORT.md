# Go2 DeepStream frontend trial — 2026-11-30

This report covers the initial compatibility route with CPU RGB stripping. The
subsequent [GPU color-conversion trial](GPU_REPORT.md) measured 18.80 ms CPU vs
14.20 ms GPU-color frontend latency; neither trial measures full VLM recognition.

The tested host-RGB path did not show a useful latency improvement. Across the
80 measurements for each method, pooled median CPU decode was **18.97 ms**, and
the Jetson/DeepStream path was **20.16 ms**. This is a preprocessing microbenchmark,
not a complete VLM recognition comparison.

## Conditions

- Actual robot: aarch64 Jetson, JetPack 6.2.2, L4T R36.5.0; DeepStream 7.1 installed.
- Four existing 1920x1080 JPEGs; no camera or movement APIs used.
- Twenty measurements per method per image, 160 timed measurements total.
- Two warmups per method per image excluded; CPU/hardware order alternated.
- No inference engine, model, driver, power-mode or normal live-entry changes.
- No active llama-server was found during the initial check. This is a short trial,
  without continuous clock/thermal sampling or a long-running load guarantee.

| Saved input | CPU JPEG-to-RGB median | Jetson/DeepStream median | CPU p95 | Jetson/DeepStream p95 |
|---|---:|---:|---:|---:|
| 00000478 — door | 21.71 ms | 20.80 ms | 23.54 ms | 23.67 ms |
| 00002190 — table scene | 19.01 ms | 21.70 ms | 23.35 ms | 24.06 ms |
| 00002214 — cabinet scene | 18.86 ms | 22.92 ms | 23.19 ms | 24.13 ms |
| 00002235 — fridge scene | 17.33 ms | 17.27 ms | 19.82 ms | 22.48 ms |

## Working path and image checks

`appsrc -> jpegparse -> nvjpegdec -> nvvidconv -> NVMM RGBA -> nvvideoconvert -> host RGBA -> videoconvert -> host RGB -> appsink`

The JPEG decoder and buffer conversion use the Jetson/DeepStream stack; the final
RGBA-to-RGB conversion uses CPU videoconvert. Copying back to host memory is
included. This is not a zero-copy GPU inference pipeline.

All four output dimensions matched, and input hashes remained unchanged. Mean
absolute RGB differences against CPU decoding were below 0.30 per channel on a
0–255 scale. Decoded sample images were saved; the door output was visually
checked. This checks decode integrity, not VLM detection accuracy.

The initial direct-RGB path failed caps negotiation. A direct decoder-RGBA route
ran but produced a black image and was rejected by pixel validation. Neither
failed route contributed timings to the table.

## Interpretation

The current SDK camera reader only validates JPEG headers and passes the original
JPEG bytes to llama-server. It does not perform the CPU full decode used as the
diagnostic reference in this table. Replacing it with a new full-decode frontend
could add work unless the downstream boundary is redesigned.

This trial gives no evidence that adding this frontend will shorten the current
approximately 3–5 second VLM recognition requests. It does not measure Qwen token
generation, camera capture delay, live frame age, overlay cost or network display.
An inference engine consuming GPU tensors directly would be a different design
and needs its own end-to-end test. The normal recognition pipeline was retained.

Raw samples and environment: [benchmark.json](benchmark.json), [environment.json](environment.json).

Robot evidence: `/home/unitree/VLM_Go2/runtime/deepstream_compare/20261130T131800_299150Z/`.
