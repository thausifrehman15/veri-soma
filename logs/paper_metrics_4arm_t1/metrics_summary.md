# VERI-SOMA Paper Metrics & Ablation Summary

## 1. Per-Run Quantitative Results (Aligned to Ground-Truth Map)

| Run | Mode | GT Cov (%) | Free IoU (%) | Wall F1 @15/25cm (%) | Chamfer med/mean (cm) | Loop | Time (s) | Dist (m) | Efficiency (m²/min) | VLM Mean/P95 (ms) | Max Tilt (°) |
|---|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| `eval_baseline_t1` | `baseline` | **51.6%** | 44.9% | 61.7 / **78.5** | 11.2 / 35.9 | NO | 330.7 | 65.0 | 13.2 | 2956/3554 | 11.7 |
| `eval_belief_t1` | `belief` | **46.3%** | 41.6% | 55.8 / **70.4** | 11.2 / 46.0 | NO | 262.5 | 50.7 | 14.9 | 2819/3546 | 5.3 |
| `eval_belief_graph_t1` | `belief_graph` | **50.8%** | 44.6% | 57.6 / **73.0** | 11.2 / 42.7 | NO | 335.9 | 71.5 | 12.8 | 3084/3602 | 6.2 |
| `eval_belief_graph_chooser_t1` | `belief_graph_chooser` | **56.6%** | 48.1% | 58.9 / **74.7** | 11.2 / 31.8 | NO | 515.7 | 99.8 | 9.3 | 3576/5605 | 6.6 |

## 2. Grouped Per-Mode Ablation (Mean ± 95% t-CI)

| Mode | N | GT Cov (%) | Wall F1 @25cm (%) | Chamfer med (cm) | Loop Closed | Time (s) | Efficiency (m²/min) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| `baseline` | 1 | 51.6% | 78.5% | 11.2 | 0/1 | 330.7 | 13.2 |
| `belief` | 1 | 46.3% | 70.4% | 11.2 | 0/1 | 262.5 | 14.9 |
| `belief_graph` | 1 | 50.8% | 73.0% | 11.2 | 0/1 | 335.9 | 12.8 |
| `belief_graph_chooser` | 1 | 56.6% | 74.7% | 11.2 | 0/1 | 515.7 | 9.3 |

## 3. Generated Figures

- `fig1_gt_overlays_grid.png`
- `fig1_gt_overlays_grid.pdf`
- `fig2_exploration_vs_time.png`
- `fig2_exploration_vs_time.pdf`
- `fig3_ablation_metrics.png`
- `fig3_ablation_metrics.pdf`
- `fig4_vlm_latency_safety.png`
- `fig4_vlm_latency_safety.pdf`
