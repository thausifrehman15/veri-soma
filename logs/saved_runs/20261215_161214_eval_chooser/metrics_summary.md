# VERI-SOMA Saved Run Metrics — `eval_chooser`

- **Saved At (UTC)**: `2026-12-15T16:12:14+00:00`
- **Run Window (UTC)**: `2026-12-15T16:06:58+00:00` → `2026-12-15T16:12:13+00:00` (**315.5 s**)
- **Trajectory**: distance `60.68 m`, max reach `12.62 m`, avg speed `0.192 m/s` (275 samples)

## VLM Metrics
- **Queries**: `55` | **Latency (mean / p50 / p95)**: `2594.0 / 2830.4 / 3503.5 ms`
- **LiDAR-Rejected Hallucinations**: `59` | **Mean Floor Path Area**: `26.7%`
- **Confirmed Detections**: `{"chair": 16, "person": 8, "glass_door": 2, "door[closed]": 11, "table": 3}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 54, "SLOW_CAUTIOUS": 1}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.49 m / 1.684 m` | **Global Min Range**: `0.345 m`
- **Max IMU Tilt**: `7.52 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `10` (Open Doors: `0`, Closed Doors: `5`)
- **Temporary Landmarks**: `6` | **Hazard Zones**: `0`
- **Pathways**: `12` (Total Length: `121.82 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
