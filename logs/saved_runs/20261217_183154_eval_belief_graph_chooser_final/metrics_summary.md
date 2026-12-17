# VERI-SOMA Saved Run Metrics — `eval_belief_graph_chooser_final`

- **Saved At (UTC)**: `2026-12-17T18:31:55+00:00`
- **Run Window (UTC)**: `2026-12-17T18:22:56+00:00` → `2026-12-17T18:31:53+00:00` (**537.3 s**)
- **Trajectory**: distance `86.93 m`, max reach `21.64 m`, avg speed `0.162 m/s` (464 samples)

## VLM Metrics
- **Queries**: `88` | **Latency (mean / p50 / p95)**: `3014.0 / 3340.9 / 3697.2 ms`
- **LiDAR-Rejected Hallucinations**: `172` | **Mean Floor Path Area**: `25.5%`
- **Confirmed Detections**: `{"table": 9, "chair": 46, "person": 17, "door[closed]": 4, "door[open]": 2}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 82, "SLOW_CAUTIOUS": 6}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.48 m / 1.582 m` | **Global Min Range**: `0.34 m`
- **Max IMU Tilt**: `7.07 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `8` (Open Doors: `1`, Closed Doors: `1`)
- **Temporary Landmarks**: `6` | **Hazard Zones**: `0`
- **Pathways**: `18` (Total Length: `158.29 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
