# Door layout display prior — 2026-11-30

User rule: distinct doors in this environment do not touch or overlap.
The display publisher now keeps the first fully emitted door in each conflicting
image region. A later door is hidden if its valid box intersects or touches a
previously retained door box, including an edge or corner. Any positive gap is
allowed. The rule applies to normalized image boxes, not physical 3D door poses.

Only door display instances are filtered. Person/table/chair boxes and their
mutual overlaps are preserved. Non-overlapping doors remain separate. Boxes
are never merged, split, expanded or moved; Open remains green and Closed red.
For overlapping state conflicts, the first emitted state is kept and the
conflict is recorded. Model order is not claimed to be confidence or accuracy.

Raw replies and inference events preserve the original predictions. Published
snapshots report raw_detection_count and door_layout, including suppressed raw
indices, the retained raw index and the reason. The English UI reports how many
touching/overlapping door predictions were hidden. Keeping the first emitted
door also prevents an extra later box from replacing the earlier streaming box.
The same display rule is reapplied to static held results without new inference.

47 protocol, stream, static-view and door-layout tests pass on PC and Go2.
Tests cover separate doors, area overlap, edge/corner contact, state/color
conflict, an erroneous bridge box, streaming prefixes, untouched furniture/
people and retained raw text/JPEG identity. JavaScript checks cover the hidden
prediction notice and existing state-color/frame-alignment behavior.

This change does not modify the GPU model, prompt, grammar or output limit and
adds no second inference pass. It does not establish model accuracy. A single
oversized box cannot be split into true separate doors by this rule; a first
false door can also suppress a later true door if their predicted boxes conflict.
Raw output remains available for checking such cases. No two-real-door scene
was physically staged or labeled for a new recognition-accuracy measurement.

## Deployment state

The owned live camera/model processes were stopped for the update. Code was
uploaded and all 47 tests passed on the robot. Restart then found another
Ollama llama-server outside VLM_Go2. Read-only memory checks showed constrained
GPU headroom; a guarded coexistence attempt did not pass the memory check and
did not start a new camera/model process. That external service was not stopped.

The user explicitly selected keeping Ollama and not resuming live recognition.
The VLM project remains deployed but stopped. No restart is pending or scheduled.
No original Unitree/go2_slam_vlm code, model weights, power settings or motion
controls were changed. Further live startup requires the user to resume it.
