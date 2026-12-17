# VERI-SOMA Saved Run Metrics — `eval_baseline_t1`

- **Saved At (UTC)**: `2026-12-17T14:22:39+00:00`
- **Run Window (UTC)**: `2026-12-17T14:17:08+00:00` → `2026-12-17T14:22:39+00:00` (**330.7 s**)
- **Trajectory**: distance `65.02 m`, max reach `21.98 m`, avg speed `0.197 m/s` (288 samples)

## VLM Metrics
- **Queries**: `56` | **Latency (mean / p50 / p95)**: `2956.3 / 3170.3 / 3554.5 ms`
- **LiDAR-Rejected Hallucinations**: `101` | **Mean Floor Path Area**: `25.8%`
- **Confirmed Detections**: `{"person": 6, "chair": 30, "door[closed]": 1, "table": 1}`
- **Cognitive Actions**: `{"SLOW_CAUTIOUS": 2, "CONTINUE_AUTONOMOUS": 54}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.48 m / 1.639 m` | **Global Min Range**: `0.37 m`
- **Max IMU Tilt**: `11.69 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `3` (Open Doors: `0`, Closed Doors: `1`)
- **Temporary Landmarks**: `8` | **Hazard Zones**: `2`
- **Pathways**: `15` (Total Length: `141.67 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
