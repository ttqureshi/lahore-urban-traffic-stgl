# Results for the final report (all numbers read from `results/*/metrics*.json`)

Built with `python -m models.aggregate --results_dir results` (run from `phase1/`).
42 runs. Seeds s0 and s1 are averaged where both exist; that is only Chronos + GAT (road) and Chronos + MLP.
Every other row is a single seed (s0).

Setup used in every number below: horizons h1/h2/h4 = 16/32/64 min ahead. A segment counts as congested
when red_share >= 0.2. Test period 23 Sep to 14 Oct 2025 (chronological split), 1847 test anchors, 4577 road segments.
Positive rate in the test targets is 2.51%. MAE is on the congestion score (0 to 1). F1 uses the decision cut tuned on validation.
"Chronos" in the adapter rows means Chronos-Bolt-small (frozen) with a trained adapter on top.

## Files

LaTeX tables (`tabular` only, need `booktabs`), all in `phase1/results/tables/`:

| What | .tex | .csv |
|---|---|---|
| Main comparison, MAE/F1/AUPRC at h1/h2/h4 (paper width) | `main_compact.tex` | `main_compact.csv` |
| Main comparison, full (MAE/RMSE/F1/AUROC/AUPRC) | `main.tex` | `main.csv` |
| Transitions (emergence F1 + AUPRC, persistence F1, dissipation F1) | `transitions.tex` | `transitions.csv`, `transition_counts.csv` |
| Does Chronos need a graph (MLP vs GAT road/learned/both, no-embedding) | `chronos_graph.tex` | `chronos_graph.csv` |
| Little data, AUPRC at 5/10/25/100%, h1 and h4 | `little_data_auprc.tex` | `little_data_auprc.csv` |
| Little data, MAE/F1/AUPRC/Em. F1 at h2 | `little_data.tex` | `little_data.csv` |
| Position-feature ablation | `position_ablation.tex` | `position_ablation.csv` |
| Weather ablation | `weather_ablation.tex` | `weather_ablation.csv` |
| Re-scored at red_share >= 0.5 | `rethresh_0.5.tex` | `rethresh_0.5.csv` |
| Road type at h2 (AUPRC / MAE / Em. F1) | `road_type_AUPRC.tex`, `road_type_MAE.tex`, `road_type_EmF1.tex` | `road_type.csv` |
| Peak vs off-peak at h2 | `peak_AUPRC.tex`, `peak_MAE.tex`, `peak_EmF1.tex` | `peak.csv` |
| Parameters, epochs, training minutes | (none) | `cost.csv` |
| Every run, every metric | (none) | `summary_all.csv`, `breakdown_all.csv` |
| Per-segment MAE (7 runs, 3 horizons) and map statistics | (none) | `per_segment_mae.csv`, `error_diff_stats_h1.csv`, `error_diff_stats_h4.csv` |

Figures, all in `phase1/results/figures/`, each as `.pdf` and `.png` (300 dpi), sized for a 3.5 in column:

- `learning_curve`: AUPRC vs share of training data, 16 and 64 min panels; Chronos+GAT, Chronos+MLP, GWN no graph, GWN road+adaptive, DCRNN, historical avg.
- `auprc_vs_horizon`: AUPRC at 16/32/64 min; persistence, historical avg., GWN road, DCRNN, STGCN, Chronos-Bolt zero-shot, Chronos+MLP, Chronos+GAT road.
- `transition_f1`: emergence / persistence / dissipation F1 at 16 and 64 min for the same 8 models.
- `error_diff_map_fm_gat_map_s0_vs_fm_mlp_map_s0_h{1,4}` and `error_diff_map_fm_gat_map_s0_vs_gwn_map_s0_h{1,4}`: per-segment MAE difference maps (blue = Chronos+GAT better). These use seed 0 only.

## 1. Main comparison (full training data, all features)

AUPRC is the headline metric (positives are rare, 2.5%).

| Model | MAE h1 | F1 h1 | AUPRC h1 | MAE h2 | F1 h2 | AUPRC h2 | MAE h4 | F1 h4 | AUPRC h4 |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.0114 | 0.710 | 0.617 | 0.0132 | 0.663 | 0.549 | 0.0157 | 0.603 | 0.466 |
| Historical avg. | 0.0180 | 0.563 | 0.564 | 0.0180 | 0.564 | 0.564 | 0.0180 | 0.564 | 0.564 |
| GWN, no graph | 0.0123 | 0.726 | 0.785 | 0.0122 | 0.689 | 0.739 | 0.0145 | 0.643 | 0.680 |
| GWN, road graph | 0.0108 | 0.724 | 0.788 | 0.0125 | 0.689 | 0.747 | 0.0140 | 0.647 | 0.694 |
| GWN, adaptive graph | 0.0108 | 0.725 | 0.782 | 0.0123 | 0.688 | 0.737 | 0.0166 | 0.643 | 0.679 |
| GWN, road + adaptive | 0.0109 | 0.724 | 0.786 | 0.0131 | 0.689 | 0.742 | 0.0142 | 0.643 | 0.686 |
| DCRNN | 0.0113 | 0.716 | 0.786 | 0.0127 | 0.685 | 0.748 | 0.0146 | 0.646 | 0.698 |
| STGCN | 0.0110 | 0.724 | 0.789 | 0.0126 | 0.690 | 0.749 | 0.0145 | 0.647 | 0.697 |
| Chronos-Bolt zero-shot | 0.0113 | 0.694 | 0.693 | 0.0127 | 0.654 | 0.641 | 0.0147 | 0.601 | 0.570 |
| Chronos-2 zero-shot (univariate)* | 0.0109 | 0.708 | 0.721 | 0.0125 | 0.667 | 0.669 | 0.0146 | 0.611 | 0.592 |
| Chronos-2 zero-shot, grouped (64)* | 0.0109 | 0.711 | 0.727 | 0.0123 | 0.670 | 0.676 | 0.0142 | 0.621 | 0.606 |
| Chronos + MLP, no graph (2 seeds) | 0.0112 | 0.726 | 0.795 | 0.0121 | 0.695 | 0.760 | 0.0132 | 0.663 | 0.722 |
| Chronos + GAT, road graph (2 seeds) | 0.0110 | 0.727 | **0.798** | 0.0123 | 0.696 | **0.764** | 0.0138 | 0.664 | **0.726** |
| Chronos + GAT, learned graph | 0.0113 | 0.725 | 0.795 | 0.0124 | 0.693 | 0.760 | 0.0140 | 0.661 | 0.722 |
| Chronos + GAT, road + learned | 0.0113 | 0.724 | 0.797 | 0.0122 | 0.693 | 0.762 | 0.0137 | 0.659 | 0.723 |

\* Chronos-2 zero-shot was scored on every 4th test anchor only (462 of 1847 anchors), so its rows are not exactly comparable.

AUROC (from `main.csv`): learned models 0.982 to 0.988 at h1 and 0.968 to 0.979 at h4. Persistence 0.905 / 0.856, Chronos-Bolt zero-shot 0.918 / 0.880.

Seed spread (s0 vs s1), AUPRC h1/h2/h4:
- Chronos + GAT road: 0.7983/0.7640/0.7264 vs 0.7977/0.7635/0.7249
- Chronos + MLP: 0.7952/0.7602/0.7221 vs 0.7951/0.7599/0.7222

Gaps: the best adapter (GAT road) beats the best graph baseline (STGCN) by 0.009 AUPRC at h1 and by 0.029 at h4 (0.726 vs 0.698 for DCRNN, 0.697 for STGCN).
GAT road beats MLP by 0.003 (h1), 0.004 (h2) and 0.004 (h4) AUPRC. These gaps are larger than the seed spread, which is at most 0.0015.
On MAE, Chronos + MLP is lowest at h2 (0.0121) and h4 (0.0132). GWN road / adaptive have the lowest MAE at h1 (0.0108).

## 2. Transitions (emergence = not congested now, congested at t+h; dissipation = the reverse)

Event counts in the test set (true events): emergence 54,762 / 63,867 / 75,531; persistence 135,122 / 125,763 / 114,108; dissipation 54,686 / 63,632 / 74,766 (h1 / h2 / h4).

| Model | Em. F1 h1 | Em. AUPRC h1 | Diss. F1 h1 | Em. F1 h4 | Em. AUPRC h4 | Pers. F1 h4 | Diss. F1 h4 |
|---|---|---|---|---|---|---|---|
| Persistence | 0.000 | 0.060 | 0.000 | 0.000 | 0.055 | 0.753 | 0.000 |
| Historical avg. | 0.240 | 0.144 | 0.553 | 0.308 | 0.218 | 0.756 | **0.667** |
| GWN, road graph | 0.262 | 0.273 | 0.379 | 0.284 | 0.288 | 0.799 | 0.518 |
| GWN, road + adaptive | 0.270 | 0.266 | 0.414 | 0.289 | 0.273 | 0.797 | 0.508 |
| DCRNN | **0.287** | 0.270 | 0.441 | 0.308 | 0.297 | 0.798 | 0.567 |
| STGCN | 0.285 | 0.271 | 0.402 | 0.327 | 0.291 | 0.801 | 0.530 |
| Chronos-Bolt zero-shot | 0.214 | 0.134 | 0.462 | 0.202 | 0.126 | 0.780 | 0.540 |
| Chronos + MLP | 0.240 | 0.271 | 0.379 | 0.321 | 0.321 | 0.816 | 0.606 |
| Chronos + GAT, road | 0.251 | 0.279 | 0.413 | 0.347 | 0.329 | **0.818** | 0.622 |
| Chronos + GAT, road + learned | 0.248 | **0.281** | 0.478 | **0.351** | **0.333** | 0.816 | 0.653 |

Emergence is the hard part: the best emergence F1 is 0.287 at h1 (DCRNN) and 0.351 at h4 (Chronos + GAT road + learned).
At h1 the graph baselines (DCRNN 0.287, STGCN 0.285) beat the Chronos adapters (0.240 to 0.251) on emergence F1. At h4 the adapters with a graph are best.

## 3. Does Chronos need a graph? (`chronos_graph.tex`)

| Adapter | AUPRC h1 | AUPRC h2 | AUPRC h4 | MAE h4 | Em. F1 h4 | Params | Epochs | Train min |
|---|---|---|---|---|---|---|---|---|
| MLP, no graph (2 seeds) | 0.795 | 0.760 | 0.722 | 0.0132 | 0.321 | 259,663 | 18 / 21 | 6.6 / 7.1 |
| GAT, road graph (2 seeds) | 0.798 | 0.764 | 0.726 | 0.0138 | 0.347 | 261,967 | 27 / 26 | 17.2 / 16.0 |
| GAT, learned graph | 0.795 | 0.760 | 0.722 | 0.0140 | 0.340 | 234,975 | 16 | 15.0 |
| GAT, road + learned | 0.797 | 0.762 | 0.723 | 0.0137 | 0.351 | 435,423 | 27 | 36.0 |
| GAT, road, no Chronos embedding (quantiles only) | 0.793 | 0.755 | 0.710 | 0.0146 | 0.331 | 228,815 | 30 | 17.9 |

Answer in one line: the road graph adds a small but consistent gain over the no-graph MLP (+0.003 to +0.004 AUPRC, +0.026 emergence F1 at h4).
The learned graph adds nothing over MLP on AUPRC. Dropping the Chronos encoder embedding costs the most (-0.016 AUPRC at h4).
Per-segment MAE map (seed 0, `error_diff_stats_h*.csv`): GAT has lower MAE than MLP on 69.7% of segments at h1, but only on 31.4% at h4.
At h4, MLP has the lower MAE overall (0.0131 vs 0.0140 for s0). So the graph helps ranking (AUPRC) but not the regression error at 64 min.
GAT vs GWN road: GAT has lower MAE on 55.8% of segments at h1 and 48.1% at h4.

## 4. Little data (`little_data_auprc.tex`, `learning_curve` figure)

The share is of training anchors only. One seed each, except the 100% Chronos rows (2 seeds).

| Model | AUPRC h1 at 5% / 10% / 25% / 100% | AUPRC h4 at 5% / 10% / 25% / 100% |
|---|---|---|
| Historical avg. | 0.240 / 0.324 / 0.405 / 0.564 | 0.240 / 0.324 / 0.406 / 0.564 |
| GWN, no graph | 0.736 / 0.761 / 0.773 / 0.785 | 0.627 / 0.654 / 0.666 / 0.680 |
| GWN, road + adaptive | 0.729 / 0.757 / 0.769 / 0.786 | 0.623 / 0.653 / 0.663 / 0.686 |
| DCRNN | 0.674 / 0.742 / 0.760 / 0.786 | 0.548 / 0.643 / 0.665 / 0.698 |
| Chronos + MLP | **0.746 / 0.767 / 0.781** / 0.795 | **0.639 / 0.679 / 0.700** / 0.722 |
| Chronos + GAT, road | 0.733 / 0.756 / 0.777 / **0.798** | 0.628 / 0.664 / 0.693 / **0.726** |

Chronos + MLP is best at every reduced share; Chronos + GAT only takes the lead at 100%.
With 25% of the data, Chronos + MLP (0.700 at h4) already matches full-data DCRNN (0.698) and beats full-data GWN road (0.694).
DCRNN suffers most at 5% (0.548 at h4). GWN without a graph is slightly better than GWN road + adaptive at 5 to 25%.
Training anchors: 159 / 309 / 802 / 3204 for 5 / 10 / 25 / 100%.
Training minutes at 5%: Chronos + MLP 0.9, Chronos + GAT 2.3, GWN none 7.0, DCRNN 14.3, GWN both 19.8.

## 5. Ablations (h2 unless stated; `position_ablation.tex`, `weather_ablation.tex`)

Position features = input features 7 to 11.

| Run | AUPRC h1 | AUPRC h2 | AUPRC h4 | MAE h2 | Em. F1 h2 | Diss. F1 h2 | Epochs |
|---|---|---|---|---|---|---|---|
| GWN road + adaptive | 0.786 | 0.742 | 0.686 | 0.0131 | 0.273 | 0.464 | 9 |
| ... w/o position | 0.785 | 0.741 | 0.685 | 0.0123 | 0.262 | 0.432 | 9 |
| ... w/o weather | 0.785 | 0.742 | 0.686 | 0.0123 | 0.245 | 0.478 | 9 |
| DCRNN | 0.786 | 0.748 | 0.698 | 0.0127 | 0.298 | 0.495 | 6 |
| ... w/o position | 0.782 | 0.742 | 0.692 | 0.0157 | 0.310 | 0.534 | 10 |
| ... w/o weather | 0.785 | 0.745 | 0.697 | 0.0124 | 0.304 | 0.542 | 10 |
| Chronos + GAT road (2 seeds) | 0.798 | 0.764 | 0.726 | 0.0123 | 0.290 | 0.523 | 26.5 |
| ... w/o position | 0.798 | 0.764 | 0.725 | 0.0122 | 0.318 | 0.505 | 30 |
| ... w/o weather | 0.799 | 0.765 | 0.728 | 0.0121 | 0.303 | 0.519 | 30 |

Takeaway: neither position features nor weather change AUPRC by more than 0.006 for any model. Weather has no measurable value at these horizons.
Caveat: the DCRNN ablation runs got 10 epochs in the 80-min budget, while the main DCRNN run got only 6. The comparison is not equal-epoch.

## 6. Road type and peak hours (h2 = 32 min)

Test positive rate by road type: motorway 0.95%, primary 3.70%, secondary 3.29%, tertiary 1.25%, trunk 2.47%.
Peak (08-10 and 17-20) is 4.25%, off-peak 2.03%.

AUPRC h2, selected rows:

| Model | motorway | primary | secondary | tertiary | trunk | peak | off-peak |
|---|---|---|---|---|---|---|---|
| Persistence | 0.403 | 0.568 | 0.590 | 0.466 | 0.469 | 0.569 | 0.540 |
| GWN, no graph | **0.592** | 0.749 | 0.775 | 0.656 | 0.660 | 0.749 | 0.733 |
| GWN, road graph | 0.591 | 0.756 | 0.780 | 0.667 | 0.668 | 0.756 | 0.741 |
| DCRNN | 0.568 | 0.758 | 0.781 | 0.672 | 0.683 | 0.757 | 0.742 |
| STGCN | 0.579 | 0.760 | 0.783 | 0.671 | 0.673 | 0.757 | 0.744 |
| Chronos-Bolt zero-shot | 0.476 | 0.656 | 0.688 | 0.536 | 0.539 | 0.649 | 0.644 |
| Chronos + MLP | 0.590 | 0.769 | 0.796 | 0.681 | 0.678 | 0.764 | 0.758 |
| Chronos + GAT, road | 0.590 | **0.776** | **0.797** | 0.682 | **0.689** | **0.770** | **0.761** |
| Chronos + GAT, road + learned | **0.594** | 0.773 | 0.795 | **0.684** | 0.683 | 0.768 | 0.758 |

- Motorways are hardest for every model (best AUPRC 0.594), with the lowest positive rate. Secondary roads are easiest (up to 0.797).
- The road graph helps the Chronos adapter most on trunk (+0.011 over MLP) and primary (+0.008) roads. It does not help on motorways.
- Peak hours have higher AUPRC than off-peak for all models (more positives), and twice the MAE (Chronos + GAT 0.0185 vs 0.0106).
- Emergence F1 at peak, h2: Chronos + GAT road + learned 0.327 (best), GWN road 0.305, STGCN 0.303, DCRNN 0.303, Chronos + GAT road 0.297, Chronos + MLP 0.268.

## 7. Re-scored at red_share >= 0.5 (`rethresh_0.5.tex`)

Positive rate drops to 0.8%. Scores come from each model's predicted red_share (the `pred_red` output), cut at 0.5.

| Model | F1 h1 | AUPRC h1 | AUPRC h4 | Em. F1 h1 |
|---|---|---|---|---|
| Persistence | 0.656 | 0.545 | 0.386 | 0.000 |
| Historical avg. | 0.289 | 0.405 | 0.406 | 0.108 |
| GWN road | 0.606 | 0.593 | 0.462 | 0.000 |
| DCRNN | 0.643 | **0.596** | 0.457 | 0.030 |
| STGCN | 0.648 | 0.586 | 0.461 | 0.009 |
| Chronos-Bolt zero-shot | 0.604 | 0.587 | 0.435 | 0.058 |
| Chronos-2 zero-shot, grouped* | 0.630 | 0.582 | 0.437 | **0.117** |
| Chronos + MLP | 0.603 | 0.587 | 0.438 | 0.056 |
| Chronos + GAT road | 0.603 | 0.587 | 0.435 | 0.057 |

At 0.5 all learned models fall into a narrow band (AUPRC h1 0.582 to 0.596), and the ranking from the 0.2 setting disappears.
Persistence has the best F1 at h1 (0.656). The graph models almost never predict emergence (F1 0.000 to 0.030).
The models were trained for the 0.2 label, and red_share was regressed with an MAE loss, so this is an out-of-design test. Report it as a limitation.

## 8. Cost (`cost.csv`; epochs and minutes are means over seeds)

| Model | Params | Epochs | Train min | Stopped by |
|---|---|---|---|---|
| GWN, no graph | 247,721 | 16 | 43.5 | early stopping |
| GWN, road graph | 280,489 | 17 | 80.3 | 80-min budget |
| GWN, adaptive | 355,645 | 12 | 80.4 | 80-min budget |
| GWN, road + adaptive | 388,413 | 9 | 80.5 | 80-min budget |
| DCRNN | 422,403 | 6 | 80.9 | 80-min budget |
| STGCN | 37,289 | 37 | 47.8 | early stopping |
| Chronos + MLP | 259,663 | 19.5 | 6.9 | early stopping |
| Chronos + GAT road | 261,967 | 26.5 | 16.6 | early stopping |
| Chronos + GAT learned | 234,975 | 16 | 15.0 | early stopping |
| Chronos + GAT road + learned | 435,423 | 27 | 36.0 | early stopping |
| Chronos zero-shot | 0 trained | n/a | n/a | n/a |

Adapter parameter counts exclude the frozen Chronos-Bolt-small, and adapter minutes exclude the one-off Chronos forward pass that builds the cache.
Chronos-2 zero-shot inference took 91.1 min (univariate) and 82.1 min (grouped) on every 4th anchor.
Settings: graph models max 40 epochs, patience 6, batch 8 (STGCN 16), lr 1e-3. Adapters max 30 epochs, patience 5, batch 8, 90-min budget.
Little-data graph runs used a 30-min budget. GWN both at 10% and 25%, and DCRNN at 25%, hit it.

## Caveats to state in the report

1. GWN (road, adaptive, both) and DCRNN were cut by the 80-min time budget, after only 6 to 17 epochs. GWN no-graph and STGCN stopped early on their own. Graph baselines may be under-trained, DCRNN (6 epochs) most of all.
2. Chronos-2 zero-shot was scored on every 4th test anchor (462 anchors). Chronos-Bolt zero-shot used all 1847.
3. For adapters, train_frac cuts only the training anchors. PCA and normalisation still use all training-period inputs, which gives the adapters a slight advantage in the little-data curve.
4. STGCN here is a one-hop forward/backward graph convolution, not the Chebyshev version from the original paper.
5. Only two Chronos configs have 2 seeds. Everything else is one seed, so differences under about 0.003 AUPRC should not be over-read.
6. The ablation epoch counts differ (see Section 5).
7. MAE for GWN/DCRNN is not monotone in horizon. For example, GWN no-graph MAE is 0.0123 at h1 but 0.0122 at h2, and GWN adaptive is 0.0166 at h4. The regression head of the time-limited models is noisy, so prefer AUPRC for ranking.
8. The per-segment maps use seed 0 only. They were computed on Kaggle (private kernel `mtayyabtahir/lahore-traffic-05-error-map`) because the prediction files are about 100 MB each. Their overall MAEs match metrics.json to 1e-8.
