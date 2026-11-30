# Visible path and same-frame location chat — 2026-11-30

Deployed only inside `/home/unitree/VLM_Go2`. Qwen3-VL-2B Q8_0 and FP16 vision
remain on CUDA (29/29 language layers; CUDA0 multimodal backend). No detector,
second model, motion commands, or changes to the other robot project.

- `scene_path`: compact rows for chair, table, person, open/closed door and one
  optional visible floor rectangle. At most five rows; output cap stays 160 tokens.
- Cyan Path is a predicted floor candidate, not a segmentation mask, collision
  check or route. Its rectangle may contain obstacles; clearance is unverified.
- Box labels add front-left/front/front-right and upper/middle/lower image,
  computed from box centers. Image height does not imply physical depth; the
  rear is not visible. Metric positions and navigation validity remain unavailable.
- Chat answers class-location questions from the displayed VLM snapshot, without
  another model request. Each answer retains the corresponding original JPEG,
  frame ID, SHA256 and age; later frames cannot rewrite that answer. Partial
  detections are explicitly provisional; invalid/stale/loading snapshots are rejected.

Validation: 52 Qwen3 protocol/stream/static/layout/scene tests passed on both PC
and robot; 26 existing recognition tests passed on PC. Browser-script tests passed
for direction labels, Chinese/English class questions, rear visibility, missing
classes, frame switches, loading, invalid results and expiry.

Physical camera smoke test: initial scene returned chair/table/closed door/path,
3.18 s total and 1.83 s first box. Later displayed frame 470 returned the same
class set, 2.87 s total and 1.52 s first box. These are individual observations,
not an accuracy or speed benchmark. A person walking through the view triggered
new inference and a person prediction; static views retained the last analysis.

Browser verification: submitted `Where are the chair and path?` while frame 453
was streaming. The answer labelled its results provisional and did not invent an
as-yet-unreturned path. Submitted `Where is the path?` on frame 470; it answered
`Front; lower image`, attached that frame, and identified the result as a retained
static analysis. Cyan Path and direction labels were visibly rendered.

The preview still uses a latest-frame slot; no waiting-frame queue was introduced.
Rollback: stop this project, then run
`VLM_OUTPUT_PROFILE=door_label_four bash live_vlm/run_qwen3_compact.sh`.

See `live_summary.json` for the initial real-camera output and source hashes.
