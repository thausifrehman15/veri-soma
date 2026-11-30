# Progressive-box GPU validation — 2026-11-30

Orin NX 16GB, Qwen3-VL-2B Q8_0, FP16 vision, CUDA engine 48ac7369, array_four English labels. Unchanged prompt, grammar, 0–1000 coordinates, four objects, 512 image-token budget and 160 output-token cap. Three saved JPEGs, two repetitions for blocking and streaming (12 timed replies); order alternates and two warmups are excluded.

| Scene | Blocking full reply | Streaming first whole box | First published snapshot | Streaming full reply | Final boxes |
|---|---:|---:|---:|---:|---:|
| 00000478 | 1.366s | 1.349s | 1.354s | 1.375s | 1 |
| chairs_wall | 2.833s | 1.339s | 1.347s | 2.825s | 4 |
| person_chair | 2.406s | 1.366s | 1.377s | 2.394s | 3 |

All 12 final replies pass validation; all four replies for each scene have identical raw outputs. Intermediate counts progress 0 → 1 → … → final count, followed by a final validation event. Both 29/29 language layers and vision are verified on CUDA0. Input hashes are unchanged, model service stopped after the test.

First-box timing measures reception and validation of a whole detection item; publication timing includes writing the matched JPEG snapshot. These are not camera-exposure-to-browser-paint measurements. The live file bridge checks every 50 ms and browser polls every 150 ms; network, rendering and scheduling add delay. Full completion time and output-token count are not reduced by streaming. A one-object scene gains little because its first box is already near the end of the reply.

Only fully parsed, validated coordinates are displayed provisionally on their exact input JPEG. New frames clear old boxes. Missing terminal markers, truncated responses, invalid geometry and stream errors clear provisional boxes. The UI keeps English labels and class colors, labels partial progress, and rejects out-of-order image decoding. This change does not improve the model’s remaining false detections or establish moving-camera/navigation accuracy.

Checks: 27 Qwen3 protocol/stream tests pass on PC and robot, including a real local HTTP server which waits for the first-box callback before finishing its response; 26 existing preview/parser compatibility tests pass on PC. Isolated JavaScript tests verify append-only box updates, mismatched image-load prevention, expiry and failure clearing.

Run: `bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh`. Rollback: `VLM_STREAM_RESULTS=0 bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh`. Live camera recognition was not started by this validation.

[Raw observations](observations.json) · [Summary](summary.json).
