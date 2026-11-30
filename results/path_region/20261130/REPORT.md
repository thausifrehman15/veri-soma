# Main irregular floor region — 2026-11-30

The production `scene_path` model still returns a floor ROI in the same request
as object boxes (Qwen3 2B Q8 + FP16 vision, 160 output-token cap). A CPU-only
appearance refinement now extracts the main region inside that ROI from the
exact analyzed JPEG, at 320-pixel working width. No second learned model.

Two GrabCut iterations, conservative object-envelope exclusions, opening and
largest-connected-component filtering retain one large region, with a minimum
area of 4% of the image. Large interior holes remain unfilled. The renderer uses
the resulting contour and holes with an even-odd translucent fill, without an
outline or a rectangle fallback. Failure hides Path while retaining other objects.
Raw VLM results are preserved. A single cached refinement avoids repeating work
for the same streamed observation; it is not a queue of pending camera frames.

Saved real-frame validation: 26 exterior vertices, 17.75% image area, 152.6 ms
CPU refinement; see `summary.json` for input SHA256 and exact contour. This is
one saved-frame measurement, not an accuracy or speed benchmark. The reference
ROI came from a saved `scene_polygon` observation's envelope; the production
`scene_path` request uses the established ROI contract. Synthetic regressions
also covered large notches, obstacle holes and failure without fabricated fill.

Direct 2B vertex generation was tested first but produced repeated vertices,
rectangles, person-shaped regions and omitted objects. The optional experimental
`scene_polygon` profile is not the default. Production therefore does not spend
additional generation tokens on vertices or claim VLM-native segmentation.

64 Python regressions passed on PC and robot; browser-script checks passed for
polygon fill, no rectangular shading, object boxes, directions and same-frame chat.
This is an approximate image region, not calibrated free space or a safe route.

Deployment is present in `/home/unitree/VLM_Go2`. During the final restart an
external model server occupied the GPU (3041 MiB free). It was left running as
previously requested. The current page has live camera on the left and an
explicitly labelled SAVED analysis on the right, demonstrating the new contour;
new GPU detection is paused. Stop this project's preview before restarting
`bash live_vlm/run_qwen3_compact.sh` once GPU headroom is available.
