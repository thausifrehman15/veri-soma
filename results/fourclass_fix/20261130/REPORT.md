# Four-class recall and door-state colors — 2026-11-30

The user reported that after adding door state, people/furniture were omitted
or mislabeled as doors. A saved-image GPU comparison reproduces the omissions:
the preceding six-field door profile returns [] on person/chair and multi-chair
images, while it returns doors on the door inputs. Code inspection confirms
all four classes were allowed by grammar, parser and UI; this was not an
intentional display filter. Prompt emphasis and output-contract changes are
plausible contributors, not independently isolated causes.

## Selected change

The current `door_label_four` profile keeps every wire row at five elements:
`[label,x1,y1,x2,y2]`. Labels are person, chair, table, open door or closed door.
Parsing maps the last two to public class door with door_state open/closed.
The full image and one Q8 GPU request are still used; FP16 vision, 512 image
tokens, 160 output tokens, four-instance cap, streaming and static pause remain.
The prompt includes furniture/people and confines the solid-color cue to the
door leaf; it also excludes cabinets/drawers/worktops as room entrances.

- Door Open: green `#22c55e`.
- Door Closed: red `#ef4444`.
- Person/table/chair retain their previous class names and colors.

No predictions are relabeled by heuristics, hidden, deduplicated or geometrically
repaired. These wire-label mappings are explicit contract decoding, not a
post-generation attempt to correct what the model saw.

## Final GPU comparison

Six unchanged JPEGs, two requests per image per variant, 24 complete parse-valid
responses. Both repetitions produce the same raw text within each variant/image.
Requests use the owned live CUDA model server; live requests and changing device
load can affect timings. This is a classification probe, not a controlled speed
comparison or an accuracy benchmark.

| Input | Prior profile predictions | Selected profile predictions |
|---|---|---|
| person_chair | Empty | Person, chair, table |
| chairs_wall | Empty | Three chairs, one table |
| previous_view (closed door) | Closed door | Closed door |
| current_view (open door with people/furniture) | Open door only | Person, chair, table, open door |
| 00002235 (fridge/partial chair) | Empty | Two repeated chair boxes |
| 00002190 (table/cabinets) | Empty | Table plus a false closed-door box |

Private paired overlays were visually checked for person_chair, chairs_wall,
the closed door and open door. The human/chair and multi-chair/table targets
are recovered in these examples. The right cabinet/counter in person_chair is
still mislabeled table; the kitchen/table image still has a cabinet-door false
positive, and the partial chair still repeats. Box ranges also vary. Returning
more categories does not establish correct labels or boxes for every instance.

An initial equal-priority prompt with the old six-field shape recovered people
but missed the closed door and introduced a poster/person error. It was not
deployed. A uniform-shape candidate recovered the key positives but retained a
cabinet error. The selected short frame/cabinet cue preserved the key positives
and reduced the repeated-chair replies in this probe, but did not eliminate the
cabinet error. No claim of a full accuracy fix or global false-positive removal
is made. Intermediate raw data stays in runtime/fourclass_fix*.

## Validation and live state

39 protocol, stream and static-view tests pass on PC and Go2. They verify
mixed classes, preserved furniture fields/colors, natural door-label decoding,
both state colors and complete-row streaming. JavaScript tests verify red/green
stroke colors and Open/Closed text. The deployed candidate request matches the
GPU-tested request exactly.

After the owned program restart, the live API returns person and chair results
again using door_label_four. Static gating and first-box streaming remain
enabled. All changes stay inside VLM_Go2; no original Unitree/go2_slam_vlm code,
power configuration or movement control is changed.

[Raw observations](observations.json) · [Summary](summary.json) ·
[Old request](old_request.json) · [Selected request](new_request.json).
Private input/overlay files remain in runtime; overlay comparisons apply current
display colors to both columns and do not represent the old UI color palette.

Run: `bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh`.
Legacy no-state baseline: `VLM_OUTPUT_PROFILE=array_four bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh`.
