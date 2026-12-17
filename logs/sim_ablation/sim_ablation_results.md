# Offline Zero-Leakage Raycast 4-Arm Ablation (on `lab_corridor.yaml`)

> **Seeds per arm**: `N=5` | **Total episodes**: `40` | **Zero GT leakage**: robot builds map strictly from raycast scans.

| Scenario | Arm | N | GT Cov (%) | Return Home (%) | Glass Bumps | Return Aborts | Dist (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| `open_loop` | `baseline` | 5 | **67.7 ± 20.4%** | **60%** | 0.00 ± 0.00 | 4.40 ± 5.09 | 68.1 |
| `open_loop` | `belief` | 5 | **69.9 ± 22.9%** | **60%** | 0.00 ± 0.00 | 5.60 ± 4.08 | 76.0 |
| `open_loop` | `belief_graph` | 5 | **72.6 ± 28.5%** | **80%** | 0.00 ± 0.00 | 2.40 ± 4.08 | 79.0 |
| `open_loop` | `belief_graph_chooser` | 5 | **64.7 ± 26.1%** | **80%** | 0.00 ± 0.00 | 1.60 ± 4.44 | 68.3 |
| `broken_loop` | `baseline` | 5 | **47.9 ± 6.8%** | **60%** | 4.00 ± 9.74 | 4.40 ± 5.09 | 52.5 |
| `broken_loop` | `belief` | 5 | **47.4 ± 11.6%** | **60%** | 1.60 ± 3.79 | 4.80 ± 4.51 | 48.6 |
| `broken_loop` | `belief_graph` | 5 | **49.9 ± 20.8%** | **60%** | 2.80 ± 4.84 | 3.60 ± 5.09 | 47.0 |
| `broken_loop` | `belief_graph_chooser` | 5 | **51.1 ± 19.1%** | **60%** | 2.80 ± 4.84 | 3.60 ± 5.09 | 49.6 |
