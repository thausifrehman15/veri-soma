# VERI-SOMA Saved Run Metrics — `eval_baseline_final`

- **Saved At (UTC)**: `2026-12-17T20:07:55+00:00`
- **Run Window (UTC)**: `2026-12-17T19:56:20+00:00` → `2026-12-17T20:07:55+00:00` (**695.1 s**)
- **Trajectory**: distance `91.27 m`, max reach `19.54 m`, avg speed `0.131 m/s` (576 samples)

## VLM Metrics
- **Queries**: `109` | **Latency (mean / p50 / p95)**: `3379.6 / 3296.2 / 7366.4 ms`
- **LiDAR-Rejected Hallucinations**: `97` | **Mean Floor Path Area**: `27.7%`
- **Confirmed Detections**: `{"chair": 30, "person": 6, "table": 4, "door[open]": 5, "door[closed]": 9}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 108, "SLOW_CAUTIOUS": 1}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.48 m / 1.488 m` | **Global Min Range**: `0.362 m`
- **Max IMU Tilt**: `7.56 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `11` (Open Doors: `2`, Closed Doors: `6`)
- **Temporary Landmarks**: `3` | **Hazard Zones**: `0`
- **Pathways**: `17` (Total Length: `190.54 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
