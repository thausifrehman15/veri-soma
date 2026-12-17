# VERI-SOMA Saved Run Metrics — `eval_belief_graph_chooser_t1`

- **Saved At (UTC)**: `2026-12-17T15:38:11+00:00`
- **Run Window (UTC)**: `2026-12-17T15:29:34+00:00` → `2026-12-17T15:38:10+00:00` (**515.7 s**)
- **Trajectory**: distance `99.80 m`, max reach `20.38 m`, avg speed `0.194 m/s` (446 samples)

## VLM Metrics
- **Queries**: `79` | **Latency (mean / p50 / p95)**: `3576.4 / 3372.5 / 5605.4 ms`
- **LiDAR-Rejected Hallucinations**: `166` | **Mean Floor Path Area**: `28.6%`
- **Confirmed Detections**: `{"person": 30, "chair": 40, "door[closed]": 6, "table": 7, "door[open]": 1}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 73, "SLOW_CAUTIOUS": 6}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.486 m / 1.83 m` | **Global Min Range**: `0.37 m`
- **Max IMU Tilt**: `6.63 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `6` (Open Doors: `1`, Closed Doors: `1`)
- **Temporary Landmarks**: `6` | **Hazard Zones**: `0`
- **Pathways**: `10` (Total Length: `88.84 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
