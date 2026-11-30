# Q4 deployment review — 2026-11-30

Qwen3-VL-2B Q4_K_M runs successfully on the robot GPU with the same FP16 mmproj.
All four passes verify 29/29 language layers and vision on CUDA0; 48/48 replies
pass parsing. Model and FP16 vision hashes match models/assets.json. The language
CUDA model buffer changes from 1743.77 MiB (Q8) to 1050.43 MiB (Q4); this is not
total process memory. The engine, prompt/grammar, six JPEGs, 512 image-token budget,
160 output-token limit and four-instance limit are unchanged.

Across the measured replies, median decode throughput rises from 37.12 to
44.16 token/s (about 19%). This is not an equivalent total-latency gain: changed
predictions can generate more tokens, and inclusive prompt time remains about
0.82–0.85 seconds. GPU temperatures rise over the run: recorded post-request
GPU readings are 72.3–90.8 C for Q8 and 80.4–89.3 C for Q4. Q8/Q4/Q4/Q8 order
reduces simple order bias, but this is not a thermally controlled benchmark.
No power, cooling, clocks or system configuration were changed.

| Scene | Q8 median | Q4 median | Review |
|---|---:|---:|---|
| Door | 1.389 s | 1.338 s | One door in both; Q4 box is slightly wider/taller. |
| Several chairs / table | 2.893 s | 2.587 s | Same label counts, but Q4 overlaps/duplicates the central chair area and changes the table box. |
| Person / chair | 2.431 s | 2.682 s | Q4 adds a false room-door box on the right cabinet in all four replies; 59 → 79 output tokens. |
| Fridge / edge chair | 1.840 s | 2.489 s | Repeated identical chair boxes increase from two to four; 36 → 70 output tokens. |
| Table / right edge | 3.308 s | 2.803 s | Both produce false/repeated chair boxes over the table; Q4 is not an accuracy improvement. |
| Cabinet / right edge | 2.055 s | 1.825 s | Both falsely label a chair; Q4 changes its box substantially. |

All six paired images were visually inspected. These are model predictions,
not human-labeled ground truth; no mAP or general accuracy claim is made. No
boxes were repaired, extended, deduplicated or filtered to improve these results.
Equal counts and format validity do not establish equal recognition quality.

## Selection and run

Q4 remains an independent trial because it increases false-door and duplicate
predictions in this comparison. The existing Q8 default is retained. The user
can explicitly test Q4 with FP16 vision and the compact-array interface:

```bash
bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_q4.sh
```

Q8 rollback: `bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh`.
Both use the candidate CUDA engine. Stop either with
`bash /home/unitree/VLM_Go2/tools/stop_live_vlm.sh`.

The offline test stops its own model/telemetry processes; it never opens the
camera or sends movement commands. [Timings](REPORT.md),
[per-image comparison](comparison.json), [raw observations](observations.json).
