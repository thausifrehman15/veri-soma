# VERI-SOMA Saved Run Metrics — `eval_belief_graph_chooser_aligned`

- **Saved At (UTC)**: `2026-12-17T19:54:46+00:00`
- **Run Window (UTC)**: `2026-12-17T19:39:29+00:00` → `2026-12-17T19:54:45+00:00` (**916.9 s**)
- **Trajectory**: distance `111.70 m`, max reach `16.10 m`, avg speed `0.122 m/s` (733 samples)

## VLM Metrics
- **Queries**: `118` | **Latency (mean / p50 / p95)**: `4237.1 / 3567.5 / 8801.5 ms`
- **LiDAR-Rejected Hallucinations**: `192` | **Mean Floor Path Area**: `25.2%`
- **Confirmed Detections**: `{"chair": 53, "person": 8, "table": 2, "door[open]": 7, "door[closed]": 12, "glass_door": 2}`
- **Cognitive Actions**: `{"CONTINUE_AUTONOMOUS": 114, "SLOW_CAUTIOUS": 4}`

## LiDAR & IMU Metrics
- **Front Clearance (min / mean)**: `0.483 m / 1.578 m` | **Global Min Range**: `0.381 m`
- **Max IMU Tilt**: `11.77 deg` | **Slip Samples**: `0`

## Semantic Map Summary
- **Static Landmarks**: `9` (Open Doors: `1`, Closed Doors: `5`)
- **Temporary Landmarks**: `0` | **Hazard Zones**: `1`
- **Pathways**: `18` (Total Length: `191.37 m`)

## Autonomous Explorer Summary
- **Logged Samples**: `0` | **State Counts**: `{}`
- **Deferred Doors (GAP_EXPLOIT)**: `{"queued_total": 0, "reachable_at_queue": 0, "unreachable_at_queue": 0, "unreachable_fraction": 0.0, "unreachable_flagged": false, "entered": 0, "entered_reachable": 0, "reachable_entry_rate": null, "failed": 0, "failed_reasons": {}, "remaining_queued": 0}`
