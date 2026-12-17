# VERI-SOMA Saved Run Metrics — `eval_chooser_t1`

- **Saved At (UTC)**: `2026-12-17T14:39:49+00:00`
- **Run Window (UTC)**: `2026-12-17T14:34:34+00:00` → `2026-12-17T14:39:48+00:00` (**313.7 s**)
- **Trajectory**: distance `41.54 m`, max reach `22.57 m`, avg speed `0.132 m/s` (274 samples)

## VLM Metrics
- **Queries**: `48` | **Latency (mean / p50 / p95)**: `1819.3 / 821.5 / 3576.0 ms`
- **LiDAR-Rejected Hallucinations**: `32` | **Mean Floor Path Area**: `30.5%`
- **Confirmed Detections**: `{"person": 2, "chair": 1, "door[open]": 1, "door[closed]": 8}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 47, "SLOW_CAUTIOUS": 1}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.481 m / 1.234 m` | **Global Min Range**: `0.379 m`
- **Max IMU Tilt**: `22.67 deg` | **Slip Samples**: `4`

## Semantic Map Summary
- **Static Landmarks**: `5` (Open Doors: `1`, Closed Doors: `4`)
- **Temporary Landmarks**: `0` | **Hazard Zones**: `1`
- **Pathways**: `10` (Total Length: `101.62 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
