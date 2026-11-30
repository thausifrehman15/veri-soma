# Door state and deployment appearance cue — 2026-11-30

Historical first version. The current uniform-row format and green/red door
colors are described in [the four-class fix](../../fourclass_fix/20261130/REPORT.md).

The current 2B Q8 GPU live entry uses `door_state_four`. Door rows are
`["door",x1,y1,x2,y2,"open"]` or the same row ending in `"closed"`. Other
classes retain five-element rows. Coordinates remain 0..1000. Missing/invalid
door states are rejected rather than being silently mapped to closed. The
parsed class stays `door`, preserving its color, with `door_state` and
`door_state_source=vlm_single_frame` attached. The UI draws `Door Open` or
`Door Closed`; no unknown state is offered.

The user's environment-specific cue is in the same VLM prompt: door leaves
are mostly a single solid color with a simple surface; complex multicolored
patterns, dense lines, equipment and clutter should not be treated as a door
leaf. Normal frames, handles and hinges are permitted. The visible room behind
an open doorway is distinguished from the door leaf, so a complex interior is
not by itself grounds to reject an open doorway. This cue is a prompt prior,
not a pixel-level proof that an object is or is not a door.

No second model pass, YOLO, box repair, state smoothing or geometric expansion
is added. A streaming door is shown only when its complete row, including its
state, validates. Static-view pausing and old-image retention remain enabled.

## Checks and observed limitations

- 37 Qwen3 protocol/stream/static tests pass on PC and Go2. These include both
  states, shared door class/color, mixed door/non-door rows, rejection of
  invalid states and waiting for the state before publishing a streamed row.
- JavaScript tests verify the on-box text and object list for Open and Closed,
  plus cached display, expiration and frame-load ordering.
- Actual Q8 GPU requests with FP16 vision accept the new grammar. An earlier
  visibly closed door input returns closed in 1.561 s. The current visibly open
  doorway returns open in 1.492 s. These are single requests, not latency or
  accuracy distributions. Both generate 21 tokens in these observations.
- The initially selected older file turned out to contain an open view too;
  that view returned closed in 1.582 s, an observed state error. It is retained
  as a failure rather than counted as a closed-door success. File age/name is
  not ground truth. Another current-view reply returned open in 1.532 s.
- Some open-door boxes are too small and omit part of the visible doorway.
  Binary-state output and valid JSON do not establish correct localization or
  passability. No general accuracy, motion/navigation or safety claim is made.

[Probe records](observations.json) · [Request template](request_template.json).
Images stay privately in `runtime/door_state_probe` on the robot/workspace.
Source SHA256 values identify the actual model inputs; no inferred state is
overwritten after generation. The initial model probe found that the earlier
live process had already exited; the owned live session and local forwarding
were restored during deployment. No original Unitree/go2_slam_vlm code was
changed, and no movement commands were sent.

## Run and rollback

```bash
bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh
# Retained English-array baseline without door state:
VLM_OUTPUT_PROFILE=array_four bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh
```

The explicit compact launcher respects that override. Q4 and numeric-ID trial
launchers retain their previous profiles; this default change applies to the
current 2B live entry. The live service remains running for inspection.
