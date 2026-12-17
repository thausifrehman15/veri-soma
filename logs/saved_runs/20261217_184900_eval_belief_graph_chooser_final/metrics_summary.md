# VERI-SOMA Saved Run Metrics — `eval_belief_graph_chooser_final`

- **Saved At (UTC)**: `2026-12-17T18:49:00+00:00`
- **Run Window (UTC)**: `2026-12-17T18:40:35+00:00` → `2026-12-17T18:49:00+00:00` (**505.3 s**)
- **Trajectory**: distance `88.50 m`, max reach `21.17 m`, avg speed `0.175 m/s` (439 samples)

## VLM Metrics
- **Queries**: `79` | **Latency (mean / p50 / p95)**: `3149.8 / 3339.4 / 4557.3 ms`
- **LiDAR-Rejected Hallucinations**: `143` | **Mean Floor Path Area**: `27.8%`
- **Confirmed Detections**: `{"table": 7, "chair": 33, "person": 16, "door[open]": 1, "door[closed]": 3}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 76, "SLOW_CAUTIOUS": 3}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.481 m / 1.783 m` | **Global Min Range**: `0.327 m`
- **Max IMU Tilt**: `5.39 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `7` (Open Doors: `1`, Closed Doors: `2`)
- **Temporary Landmarks**: `9` | **Hazard Zones**: `1`
- **Pathways**: `12` (Total Length: `116.16 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
