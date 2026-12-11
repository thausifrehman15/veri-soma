# VERI-SOMA Workspace Rules

## Mandatory Change, Bug Fix, and Documentation Tracking

1. **Always Update `CHANGELOG_AND_BUGS.md`**:
   - On every prompt where code, configuration, launch scripts, tests, or documentation are modified or a bug is diagnosed/fixed, append a dated entry to `/home/unitree/go2_slam_vlm/CHANGELOG_AND_BUGS.md`.
   - Record: **Changes Made** (with file paths), **Bugs Found & Root Causes**, **Fixes Applied**, and **Verification** results (e.g., unit test counts or live run outcomes).

2. **Keep `README.md` Up to Date**:
   - Whenever a change adds or alters user-facing capabilities, CLI flags, ROS 2 topics, launch commands, directory layout, or workflows, update `/home/unitree/go2_slam_vlm/README.md` in the same turn so it always matches the live codebase.
   - Prefer **single-line copy-pasteable shell commands** (avoid fragile multi-line `\` continuations that break on trailing spaces).

3. **Hardware & Safety Conventions**:
   - Never push to git remotes unless explicitly requested by the user.
   - Preserve hard LiDAR, IMU tilt, and zero-`/cmd_vel` shutdown guards in any autonomous Go2 motion controller.
