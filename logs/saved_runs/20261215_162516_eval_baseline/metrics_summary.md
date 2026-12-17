# VERI-SOMA Saved Run Metrics — `eval_baseline`

- **Saved At (UTC)**: `2026-12-15T16:25:16+00:00`
- **Run Window (UTC)**: `2026-12-15T16:14:59+00:00` → `2026-12-15T16:25:15+00:00` (**616.0 s**)
- **Trajectory**: distance `142.64 m`, max reach `11.77 m`, avg speed `0.232 m/s` (511 samples)

## VLM Metrics
- **Queries**: `102` | **Latency (mean / p50 / p95)**: `3120.6 / 3332.8 / 6294.3 ms`
- **LiDAR-Rejected Hallucinations**: `136` | **Mean Floor Path Area**: `29.0%`
- **Confirmed Detections**: `{"chair": 32, "person": 14, "door[closed]": 24, "glass_door": 1, "table": 1}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 96, "SLOW_CAUTIOUS": 4, "ESCALATE_TO_HUMAN": 2}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.48 m / 1.679 m` | **Global Min Range**: `0.361 m`
- **Max IMU Tilt**: `10.68 deg` | **Slip Samples**: `2`

## Semantic Map Summary
- **Static Landmarks**: `12` (Open Doors: `0`, Closed Doors: `10`)
- **Temporary Landmarks**: `4` | **Hazard Zones**: `2`
- **Pathways**: `21` (Total Length: `206.65 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
