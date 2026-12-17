# VERI-SOMA Paper Metrics & Ablation Summary

## 1. Per-Run Quantitative Results (Aligned to Ground-Truth Map)

| Run | Mode | GT Cov (%) | Free IoU (%) | Wall F1 @15/25cm (%) | Chamfer med/mean (cm) | Loop | Time (s) | Dist (m) | Efficiency (m²/min) | VLM Mean/P95 (ms) | Max Tilt (°) |
|---|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| `eval_baseline_t1` | `baseline` | **51.6%** | 44.9% | 61.7 / **78.5** | 11.2 / 35.9 | NO | 330.7 | 65.0 | 13.2 | 2956/3554 | 11.7 |
| `eval_baseline_t2` | `baseline` | **27.2%** | 25.3% | 37.4 / **50.1** | 29.2 / 97.8 | NO | 131.4 | 23.1 | 17.5 | 2822/3552 | 5.4 |
| `eval_baseline_final` | `baseline` | **60.8%** | 53.2% | 56.6 / **78.8** | 11.2 / 19.9 | YES | 695.1 | 91.3 | 7.4 | 3380/7366 | 7.6 |
| `eval_belief_t1` | `belief` | **46.3%** | 41.6% | 55.8 / **70.4** | 11.2 / 46.0 | NO | 262.5 | 50.7 | 14.9 | 2819/3546 | 5.3 |
| `eval_chooser_t1` | `vlm_chooser` | **50.7%** | 45.6% | 49.0 / **66.6** | 15.8 / 35.9 | NO | 313.7 | 41.5 | 13.7 | 1819/3576 | 22.7 |
| `eval_belief_graph_t1` | `belief_graph` | **50.8%** | 44.6% | 57.6 / **73.0** | 11.2 / 42.7 | NO | 335.9 | 71.5 | 12.8 | 3084/3602 | 6.2 |
| `eval_belief_graph_chooser_t1` | `belief_graph_chooser` | **56.6%** | 48.1% | 58.9 / **74.7** | 11.2 / 31.8 | NO | 515.7 | 99.8 | 9.3 | 3576/5605 | 6.6 |
| `eval_belief_graph_chooser_final` | `belief_graph_chooser` | **82.8%** | 67.5% | 61.3 / **80.9** | 10.0 / 15.9 | YES | 596.2 | 87.6 | 11.8 | 3039/5688 | 22.0 |
| `eval_belief_graph_chooser_aligned` | `belief_graph_chooser` | **48.0%** | 43.4% | 56.4 / **71.4** | 11.2 / 57.2 | NO | 916.9 | 111.7 | 4.4 | 4237/8802 | 11.8 |

## 2. Grouped Per-Mode Ablation (Mean ± 95% t-CI)

| Mode | N | GT Cov (%) | Wall F1 @25cm (%) | Chamfer med (cm) | Loop Closed | Time (s) | Efficiency (m²/min) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| `baseline` | 3 | 46.5 ± 43.1% | 69.1 ± 41.0% | 17.2 ± 25.8 | 1/3 | 385.7 ± 710.1 | 12.7 ± 12.6 |
| `belief` | 1 | 46.3% | 70.4% | 11.2 | 0/1 | 262.5 | 14.9 |
| `belief_graph` | 1 | 50.8% | 73.0% | 11.2 | 0/1 | 335.9 | 12.8 |
| `belief_graph_chooser` | 3 | 62.5 ± 45.0% | 75.7 ± 12.0% | 10.8 ± 1.7 | 1/3 | 676.3 ± 527.2 | 8.5 ± 9.3 |
| `vlm_chooser` | 1 | 50.7% | 66.6% | 15.8 | 0/1 | 313.7 | 13.7 |

## 3. Generated Figures

- `fig1_gt_overlays_grid.png`
- `fig1_gt_overlays_grid.pdf`
- `fig2_exploration_vs_time.png`
- `fig2_exploration_vs_time.pdf`
- `fig3_ablation_metrics.png`
- `fig3_ablation_metrics.pdf`
- `fig4_vlm_latency_safety.png`
- `fig4_vlm_latency_safety.pdf`
