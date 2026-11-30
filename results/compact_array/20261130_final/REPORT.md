# Compact-array CUDA comparison — 2026-11-30

Same Qwen3-VL-2B Q8_0, FP16 vision encoder and CUDA engine; six unchanged images, three repetitions per profile (36 requests). Image-first ordering, 0–1000 coordinates, four classes, four instances and 160 output-token limit are retained. Profile order alternates between images and rounds. Each profile receives an excluded warmup.

| Image | Object JSON median | Compact array median | Output tokens old / new | Detection counts old / new | New empty regression |
|---|---:|---:|---|---|---|
| 00000478 | 2.011s | 1.380s | [30, 30, 30] / [19, 19, 19] | [1, 1, 1] / [1, 1, 1] | False |
| 00002190 | 0.979s | 3.335s | [2, 2, 2] / [85, 85, 85] | [0, 0, 0] / [4, 4, 4] | False |
| 00002214 | 0.979s | 2.053s | [2, 2, 2] / [43, 43, 43] | [0, 0, 0] / [2, 2, 2] | False |
| 00002235 | 2.785s | 1.812s | [57, 57, 57] / [36, 36, 36] | [2, 2, 2] / [2, 2, 2] | False |
| chairs_wall | 4.420s | 2.836s | [114, 114, 114] / [74, 74, 74] | [4, 4, 4] / [4, 4, 4] | False |
| person_chair | 3.461s | 2.377s | [86, 86, 86] / [59, 59, 59] | [3, 3, 3] / [3, 3, 3] | False |

Format-valid responses: 36/36. Format validity is not recognition accuracy. Empty regressions and missing instances cannot be counted as successful acceleration.

Per-class counts and one-to-one prediction-box agreement are in [comparison.json](comparison.json). IoU here compares two model predictions, not human ground truth. Paired images are stored privately under `C:\Users\Maggie77\Documents\ChatGPT\VLM\runtime\compact_array_compare\20261130T135110_compact_array_v3\previews`.

Default promotion requires inspecting nonempty scenes and false-positive/box changes. No synthetic boxes, output repair or hidden second inference is used.

[Raw observations](observations.json).
