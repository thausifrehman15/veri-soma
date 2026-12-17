# VERI-SOMA Paper Metrics & Ablation Summary

## 1. Per-Run Quantitative Results (Aligned to Ground-Truth Map)

| Run | Mode | GT Cov (%) | Free IoU (%) | Wall F1 @15/25cm (%) | Chamfer med/mean (cm) | Loop | Time (s) | Dist (m) | Efficiency (m²/min) | VLM Mean/P95 (ms) | Max Tilt (°) |
|---|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| `test_baseline2` | `baseline` | **77.6%** | 68.8% | 69.2 / **87.5** | 10.0 / 14.8 | YES | 283.4 | 68.5 | 23.2 | 3067/3729 | 6.0 |
| `test_belief` | `belief` | **78.1%** | 66.2% | 59.9 / **79.4** | 11.2 / 17.6 | YES | 565.6 | 82.3 | 11.7 | 2881/5345 | 7.7 |
| `eval_baseline` | `baseline` | **75.3%** | 59.6% | 60.1 / **76.8** | 10.0 / 18.1 | YES | 616.0 | 142.6 | 10.4 | 3121/6294 | 10.7 |
| `eval_belief` | `belief` | **8.0%** | 7.8% | 17.8 / **27.3** | 148.1 / 243.8 | NO | 112.7 | 5.1 | 6.0 | 3184/3938 | 5.7 |
| `eval_chooser` | `vlm_chooser` | **51.4%** | 46.6% | 55.6 / **69.5** | 11.2 / 47.0 | NO | 315.5 | 60.7 | 13.8 | 2594/3504 | 7.5 |

## 2. Grouped Per-Mode Ablation (Mean ± 95% t-CI)

| Mode | N | GT Cov (%) | Wall F1 @25cm (%) | Chamfer med (cm) | Loop Closed | Time (s) | Efficiency (m²/min) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| `baseline` | 2 | 76.5 ± 14.6% | 82.2 ± 68.0% | 10.0 ± 0.0 | 2/2 | 449.7 ± 2113.0 | 16.8 ± 81.6 |
| `belief` | 2 | 43.0 ± 445.4% | 53.4 ± 331.0% | 79.7 ± 869.7 | 1/2 | 339.1 ± 2877.3 | 8.9 ± 36.1 |
| `vlm_chooser` | 1 | 51.4% | 69.5% | 11.2 | 0/1 | 315.5 | 13.8 |

## 3. Generated Figures

- `fig1_gt_overlays_grid.png`
- `fig1_gt_overlays_grid.pdf`
- `fig2_exploration_vs_time.png`
- `fig2_exploration_vs_time.pdf`
- `fig3_ablation_metrics.png`
- `fig3_ablation_metrics.pdf`
- `fig4_vlm_latency_safety.png`
- `fig4_vlm_latency_safety.pdf`
