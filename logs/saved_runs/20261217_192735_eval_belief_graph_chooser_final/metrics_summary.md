# VERI-SOMA Saved Run Metrics — `eval_belief_graph_chooser_final`

- **Saved At (UTC)**: `2026-12-17T19:27:35+00:00`
- **Run Window (UTC)**: `2026-12-17T19:17:39+00:00` → `2026-12-17T19:27:35+00:00` (**596.2 s**)
- **Trajectory**: distance `87.63 m`, max reach `20.99 m`, avg speed `0.147 m/s` (495 samples)

## VLM Metrics
- **Queries**: `90` | **Latency (mean / p50 / p95)**: `3039.3 / 3013.2 / 5688.3 ms`
- **LiDAR-Rejected Hallucinations**: `105` | **Mean Floor Path Area**: `27.6%`
- **Confirmed Detections**: `{"chair": 27, "table": 3, "person": 7, "door[closed]": 7, "glass_door": 1}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 89, "SLOW_CAUTIOUS": 1}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.48 m / 1.376 m` | **Global Min Range**: `0.334 m`
- **Max IMU Tilt**: `22.03 deg` | **Slip Samples**: `1`

## Semantic Map Summary
- **Static Landmarks**: `7` (Open Doors: `0`, Closed Doors: `4`)
- **Temporary Landmarks**: `1` | **Hazard Zones**: `1`
- **Pathways**: `20` (Total Length: `195.78 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
