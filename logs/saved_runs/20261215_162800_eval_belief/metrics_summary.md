# VERI-SOMA Saved Run Metrics — `eval_belief`

- **Saved At (UTC)**: `2026-12-15T16:28:00+00:00`
- **Run Window (UTC)**: `2026-12-15T16:26:06+00:00` → `2026-12-15T16:27:59+00:00` (**112.7 s**)
- **Trajectory**: distance `5.06 m`, max reach `2.28 m`, avg speed `0.045 m/s` (96 samples)

## VLM Metrics
- **Queries**: `15` | **Latency (mean / p50 / p95)**: `3184.0 / 3383.7 / 3938.4 ms`
- **LiDAR-Rejected Hallucinations**: `23` | **Mean Floor Path Area**: `31.0%`
- **Confirmed Detections**: `{"chair": 4, "person": 3, "table": 4, "door[closed]": 5}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 14, "SLOW_CAUTIOUS": 1}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.484 m / 1.632 m` | **Global Min Range**: `0.405 m`
- **Max IMU Tilt**: `5.73 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `2` (Open Doors: `0`, Closed Doors: `1`)
- **Temporary Landmarks**: `2` | **Hazard Zones**: `0`
- **Pathways**: `5` (Total Length: `43.75 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
