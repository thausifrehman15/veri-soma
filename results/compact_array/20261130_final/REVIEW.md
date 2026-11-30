# Compact-array deployment review — 2026-11-30

The Qwen3 2B live trial default is now `array_four`. It keeps full English labels,
four classes, four instances, 0–1000 coordinates, 512 image-token budget and the
160 output-token limit. It does not add YOLO, another inference pass, synthetic
boxes, geometry repair or deduplication. Existing UI names/colors/directions use
the same parsed detection interface. The 4B default remains `native_four`.

## Final paired trial

Six saved images, three repetitions per profile, 36 format-valid responses;
language layers 29/29 and vision on CUDA. Q8 language weights and FP16 mmproj are
unchanged. Profiles alternate within the same server to reduce order bias.

| Scene with nonempty replies in both profiles | Object JSON | Compact array | Output tokens old → new |
|---|---:|---:|---:|
| Door | 2.011 s | 1.380 s | 30 → 19 |
| Fridge / edge chair | 2.785 s | 1.812 s | 57 → 36 |
| Several chairs / table | 4.420 s | 2.836 s | 114 → 74 |
| Person / chair | 3.461 s | 2.377 s | 86 → 59 |

Returned counts match in these four scenes, but the coordinates change. Equal
counts do not establish equal accuracy. Format changes affect both the number
of generated tokens and the model's predictions; effective decode rates also
differ. No accuracy or zero-loss speedup claim is made.

## Visual review and limitations

- Door: a single visible-door box in both outputs; no door was returned on the
  other five saved scenes in the final prompt trial.
- Multi-chair scene: both return three chairs and one table; compact output
  changes the table box and its overlap with the chair. No poster/person box is
  returned by the final prompt on this scene.
- Person scene: person and chair remain; box ranges change. Both profiles still
  label the right cabinet/counter area as table.
- Fridge scene: two identical chair boxes remain in both formats. Duplicates are
  retained in raw output rather than silently removed.
- Table scene 00002190: object JSON misses all targets; compact output returns
  one table plus three repeated chair boxes. This is a changed workload with
  false detections, not a clean speed comparison (0.979 → 3.335 s).
- Cabinet scene 00002214: compact returns a partial table and a chair in the same
  right-edge area; the chair is not visually supported. Object JSON is empty.
  This also changes detection workload (0.979 → 2.053 s).

Initial prompts are retained in separate reports. The first array prompt omitted
two previously nonempty scenes. Adding a layout example restored output but
introduced a full-image cabinet-door false positive and a poster/person box.
The final prompt adds explicit cabinet/appliance/window and poster exclusions;
it removes those particular door/person errors on this six-image set, but does
not establish general accuracy. It also means the final comparison includes
prompt refinements, not only a wire-serialization change.

The compact default is an experimental setting requested for speed testing.
Saved-image results have been inspected; live moving-camera behavior has not
been revalidated. Continue manual review and later evaluate against held-out
human labels. There is no autonomous robot motion or navigation acceptance.

## Run and revert

```bash
cd /home/unitree/VLM_Go2
# Current 2B default: compact arrays
bash live_vlm/run_qwen3_candidate.sh
# Explicit compact entry
bash live_vlm/run_qwen3_compact.sh
# Retained object-JSON baseline
VLM_OUTPUT_PROFILE=light_four bash live_vlm/run_qwen3_candidate.sh
```

The model services used for testing were stopped. No camera was opened in these
offline tests. Raw results and paired comparison files are linked in [REPORT.md](REPORT.md).
