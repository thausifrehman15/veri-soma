# Go2 GPU color-conversion trial — 2026-11-30

The GPU-color variant reduced pooled median JPEG-to-host-RGB latency from
**18.80 ms (CPU decode reference) to 14.20 ms**, saving **4.60 ms, about 24.5%**.
These are frontend measurements, not complete Qwen recognition times.

| Saved image | CPU reference median | GPU-color path median | GPU-color p95 |
|---|---:|---:|---:|
| 00000478 — door | 20.02 ms | 14.05 ms | 16.38 ms |
| 00002190 — table scene | 17.55 ms | 14.27 ms | 14.52 ms |
| 00002214 — cabinet scene | 16.68 ms | 14.29 ms | 14.93 ms |
| 00002235 — fridge scene | 19.83 ms | 14.23 ms | 15.27 ms |

## Where computation runs

- JPEG decode: Jetson hardware `nvjpegdec`.
- YUV422 to NVMM RGBA: dedicated VIC hardware, explicitly `compute-hw=2`, surface-array memory 4.
- RGBA to RGB: GPU `nvvideoconvert`, explicitly `compute-hw=1`, `copy-hw=1`, CUDA device memory 2.
- No CPU `videoconvert` in this variant. Appsrc/appsink control and return to host memory are included in measured latency.

Forcing the first YUV422 conversion onto GPU was rejected by the installed
converter (`Transform not supported using GPU for provided input format`). That
failed attempt is not included in timings. The working version uses VIC for
that required bridge and GPU for RGB conversion; it must not be called all-CUDA.

Pipeline:

`appsrc -> jpegparse -> nvjpegdec -> nvvidconv (VIC) -> NVMM RGBA -> nvvideoconvert (GPU) -> host RGB -> appsink`

## Validation and scope

JetPack 6.2.2 / L4T R36.5.0, DeepStream 7.1. Four unchanged 1920x1080 saved JPEGs,
20 repetitions per method per image, 160 timed measurements total, alternating
method order, with two warmups excluded per method per image. All image dimensions
and buffer lengths matched. RGB mean absolute differences were below 0.30 per
channel on the 0–255 scale; the decoded door image was visually checked.

The earlier compatibility route with CPU RGB stripping measured 20.16 ms pooled
median in a separate run; this follow-up removes that CPU conversion. Between-run
differences are not a controlled attribution of each individual pipeline flag.

The current SDK reader passes JPEG bytes to llama-server without this full RGB
decode. The CPU decode reference is therefore diagnostic, not the current live
frontend. No new end-to-end VLM inference measurement was made, and no recognition
speedup of seconds has been demonstrated. Language and vision inference already
run on CUDA in the existing robot configuration. The live entry, model weights,
drivers and power mode were not changed. No camera or movement was started.

Raw evidence: [benchmark_gpu.json](benchmark_gpu.json), [environment_gpu.json](environment_gpu.json).

Robot report folder: `/home/unitree/VLM_Go2/runtime/deepstream_compare/20261130T132144_120962Z/`.
