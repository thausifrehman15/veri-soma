# Static-view inference pause and door display — 2026-11-30

The live Q8 + FP16 GPU entry now skips inference while the camera view matches
the last successfully analyzed input. A small 96x72 image comparison runs on CPU,
using the existing exposure-tolerant global/local change checks. There is no
periodic model refresh. The comparison reference stays fixed at the last valid
model input, so slow accumulated view changes are not hidden by updating the
reference every camera frame. A visible scene change resumes inference; this is
an image-change heuristic, not a measurement of robot motion or odometry.

The camera preview continues independently. In the live check, all 12 successive
one-second samples retain input_sequence=32 and the same door detection, while
scene_checked_sequence advances from 114 to 171. Preview is about 5 FPS with no
camera error. Later UI checks still show the same held door, with source image
age above 140 seconds and a separate scene-check age around 0.1 seconds. The
observation timestamp is not renewed: the result is explicitly labeled held,
not a newly inferred frame. [Live samples](live_check.json).

The page says `Analysis — paused (scene unchanged)` / `Inference paused` and
keeps boxes on their original analyzed image. A held result is displayed only
while scene checks are fresh (within two seconds); camera or worker failure
therefore stops indefinite display. No boxes are copied onto the live camera.

## Door flashing diagnosis

The inspected pre-change log contains 12 consecutive completed replies with a
door. However, every new inference published an empty processing result before
new boxes arrived, briefly removing the door. If the door was generated late
in the response, its visible interval could be especially short. This display
issue can look like a missing detection; it does not prove every reported miss
was caused by the UI.

The display now retains the previous completed analysis image while waiting
for a new frame's first valid box. The image and boxes swap together when that
box arrives. A valid empty final result still removes a prior door, and an
invalid or interrupted final result clears provisional boxes. No label is
forced to door, no coordinates are repaired or smoothed, and remaining model
misses/false detections are not claimed fixed.

## Validation and run

33 Qwen3 protocol, stream and static-view tests pass on PC and robot. They cover
quiet-view skipping, local object entry, view shifts, accumulated slow motion,
old-image retention, empty/error clearing and unchanged model timestamps.
JavaScript state tests cover fresh cached display beyond the old 15-second
limit and removal when scene checks become stale, in addition to image races
and progressive boxes. Live paused display was verified in the browser.

```bash
# Default: static pause + progressive boxes, Q8 GPU and FP16 vision.
bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh
# Disable the scene gate for comparison.
VLM_STATIC_GATE=0 bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh
```

Only VLM_Go2 code and runtime files were changed. The owned recognition/preview
was restarted to apply the change, and the computer's view tunnel was reconnected.
The final live session remains running. No robot motion was commanded and no
original Unitree or go2_slam_vlm code was changed.
