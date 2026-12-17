# VERI-SOMA Saved Run Metrics — `eval_baseline_t2`

- **Saved At (UTC)**: `2026-12-17T15:57:03+00:00`
- **Run Window (UTC)**: `2026-12-17T15:54:50+00:00` → `2026-12-17T15:57:01+00:00` (**131.4 s**)
- **Trajectory**: distance `23.15 m`, max reach `9.99 m`, avg speed `0.176 m/s` (115 samples)

## VLM Metrics
- **Queries**: `23` | **Latency (mean / p50 / p95)**: `2821.9 / 3116.2 / 3552.5 ms`
- **LiDAR-Rejected Hallucinations**: `41` | **Mean Floor Path Area**: `26.0%`
- **Confirmed Detections**: `{"chair": 13, "person": 6}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 22, "SLOW_CAUTIOUS": 1}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.491 m / 1.762 m` | **Global Min Range**: `0.365 m`
- **Max IMU Tilt**: `5.42 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `0` (Open Doors: `0`, Closed Doors: `0`)
- **Temporary Landmarks**: `6` | **Hazard Zones**: `0`
- **Pathways**: `4` (Total Length: `31.28 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
