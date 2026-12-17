# VERI-SOMA Saved Run Metrics — `eval_belief_graph_t1`

- **Saved At (UTC)**: `2026-12-17T15:12:14+00:00`
- **Run Window (UTC)**: `2026-12-17T15:07:14+00:00` → `2026-12-17T15:12:14+00:00` (**299.5 s**)
- **Trajectory**: distance `41.94 m`, max reach `9.86 m`, avg speed `0.140 m/s` (257 samples)

## VLM Metrics
- **Queries**: `51` | **Latency (mean / p50 / p95)**: `3095.3 / 3295.7 / 3620.4 ms`
- **LiDAR-Rejected Hallucinations**: `86` | **Mean Floor Path Area**: `25.5%`
- **Confirmed Detections**: `{"person": 29, "table": 10, "chair": 28, "door[open]": 1, "door[closed]": 6}`
- **Cognitive Actions**: `{"SLOW_CAUTIOUS": 12, "CONTINUE_AUTONOMOUS": 39}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.483 m / 1.803 m` | **Global Min Range**: `0.375 m`
- **Max IMU Tilt**: `7.29 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `9` (Open Doors: `1`, Closed Doors: `3`)
- **Temporary Landmarks**: `4` | **Hazard Zones**: `0`
- **Pathways**: `12` (Total Length: `89.48 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
