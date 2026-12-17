# VERI-SOMA Saved Run Metrics — `eval_belief_t1`

- **Saved At (UTC)**: `2026-12-17T14:27:48+00:00`
- **Run Window (UTC)**: `2026-12-17T14:23:25+00:00` → `2026-12-17T14:27:48+00:00` (**262.5 s**)
- **Trajectory**: distance `50.69 m`, max reach `19.10 m`, avg speed `0.193 m/s` (229 samples)

## VLM Metrics
- **Queries**: `47` | **Latency (mean / p50 / p95)**: `2818.6 / 3238.3 / 3546.1 ms`
- **LiDAR-Rejected Hallucinations**: `76` | **Mean Floor Path Area**: `27.9%`
- **Confirmed Detections**: `{"chair": 14, "table": 2, "person": 5, "door[open]": 1, "door[closed]": 4}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 45, "SLOW_CAUTIOUS": 2}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.482 m / 1.656 m` | **Global Min Range**: `0.367 m`
- **Max IMU Tilt**: `5.32 deg` | **Slip Samples**: `1`

## Semantic Map Summary
- **Static Landmarks**: `4` (Open Doors: `1`, Closed Doors: `1`)
- **Temporary Landmarks**: `5` | **Hazard Zones**: `1`
- **Pathways**: `8` (Total Length: `89.71 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
