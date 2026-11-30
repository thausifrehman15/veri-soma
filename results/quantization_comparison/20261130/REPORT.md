# Qwen3-VL-2B Q8 / Q4 GPU comparison — 2026-11-30

Only language-weight quantization changes. Both use the same FP16 mmproj (SHA256 checked), CUDA engine 48ac7369, array_four prompt/grammar, 512 image-token budget, 160 output-token limit, four allowed classes and four instances. Six identical JPEGs, four timed replies per image per quantization (48 total). Pass order Q8 → Q4 → Q4 → Q8 reduces simple time-order bias; each pass has an excluded warmup. GPU clock/thermal state can still vary. No camera or movement is started.

| Image | Q8 request median | Q4 request median | Q8 / Q4 output tokens | Q8 / Q4 detection counts | Q8 / Q4 decode tok/s |
|---|---:|---:|---|---|---:|
| 00000478 | 1.389s | 1.338s | [19, 19, 19, 19] / [19, 19, 19, 19] | [1, 1, 1, 1] / [1, 1, 1, 1] | 37.3 / 45.1 |
| 00002190 | 3.308s | 2.803s | [85, 85, 85, 85] / [81, 81, 81, 81] | [4, 4, 4, 4] / [4, 4, 4, 4] | 35.0 / 42.9 |
| 00002214 | 2.055s | 1.825s | [43, 43, 43, 43] / [39, 39, 39, 39] | [2, 2, 2, 2] / [2, 2, 2, 2] | 36.3 / 43.0 |
| 00002235 | 1.840s | 2.489s | [36, 36, 36, 36] / [70, 70, 70, 70] | [2, 2, 2, 2] / [4, 4, 4, 4] | 37.6 / 44.5 |
| chairs_wall | 2.893s | 2.587s | [74, 74, 74, 74] / [74, 74, 74, 74] | [4, 4, 4, 4] / [4, 4, 4, 4] | 37.0 / 44.2 |
| person_chair | 2.431s | 2.682s | [59, 59, 59, 59] / [79, 79, 79, 79] | [3, 3, 3, 3] / [4, 4, 4, 4] | 37.9 / 44.6 |

Format-valid replies: 48/48. Language-layer and vision CUDA placement are required for all four passes. Prompt and decode timings are recorded separately in comparison.json.

Empty, omitted or changed detections are not equal-work acceleration. Class counts and boxes must be inspected with paired images; prediction agreement IoU is not ground-truth accuracy. JPEG decoding, tokenization, sampling/grammar and HTTP/Python control may use CPU.

Raw pass evidence: observations.json. Private paired images: `C:\Users\Maggie77\Documents\ChatGPT\VLM\runtime\quantization_compare\20261130T142433_q8_q4_kxhBg3\previews`.
