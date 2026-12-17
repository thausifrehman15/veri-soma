# VERI-SOMA Saved Run Metrics — `eval_belief_graph_t1`

- **Saved At (UTC)**: `2026-12-17T15:21:39+00:00`
- **Run Window (UTC)**: `2026-12-17T15:16:03+00:00` → `2026-12-17T15:21:39+00:00` (**335.9 s**)
- **Trajectory**: distance `71.45 m`, max reach `18.45 m`, avg speed `0.213 m/s` (295 samples)

## VLM Metrics
- **Queries**: `60` | **Latency (mean / p50 / p95)**: `3084.4 / 3354.0 / 3602.1 ms`
- **LiDAR-Rejected Hallucinations**: `116` | **Mean Floor Path Area**: `30.4%`
- **Confirmed Detections**: `{"chair": 34, "door[closed]": 2, "table": 7, "person": 11}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 54, "SLOW_CAUTIOUS": 6}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.48 m / 2.055 m` | **Global Min Range**: `0.398 m`
- **Max IMU Tilt**: `6.17 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `5` (Open Doors: `0`, Closed Doors: `1`)
- **Temporary Landmarks**: `10` | **Hazard Zones**: `0`
- **Pathways**: `6` (Total Length: `60.74 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
