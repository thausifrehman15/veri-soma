# VERI-SOMA Saved Run Metrics — `eval_baseline_t2`

- **Saved At (UTC)**: `2026-12-17T15:54:20+00:00`
- **Run Window (UTC)**: `2026-12-17T15:53:54+00:00` → `2026-12-17T15:54:20+00:00` (**26.0 s**)
- **Trajectory**: distance `0.29 m`, max reach `0.27 m`, avg speed `0.011 m/s` (20 samples)

## VLM Metrics
- **Queries**: `2` | **Latency (mean / p50 / p95)**: `2721.7 / 2721.7 / 2847.1 ms`
- **LiDAR-Rejected Hallucinations**: `0` | **Mean Floor Path Area**: `29.5%`
- **Confirmed Detections**: `{"person": 2, "door[closed]": 2}`
- **Cognitive Actions**: `{"SLOW_CAUTIOUS": 1, "CONTINUE_AUTONOMOUS": 1}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `1.154 m / 1.441 m` | **Global Min Range**: `0.735 m`
- **Max IMU Tilt**: `2.39 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `1` (Open Doors: `0`, Closed Doors: `1`)
- **Temporary Landmarks**: `0` | **Hazard Zones**: `0`
- **Pathways**: `1` (Total Length: `1.96 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
