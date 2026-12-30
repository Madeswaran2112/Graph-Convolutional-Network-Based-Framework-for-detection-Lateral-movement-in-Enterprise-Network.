# Lateral Movement GCN Advanced Framework — Outputs

## Run Configuration
- **Data source**: `csv:D:\Document\Studies\Project Phase 1\Project\dataset\dataset1\NF-UNSW-NB15-v3.csv`
- **Rows loaded**: `20000`
- **Window / Stride / Buffer**: `Δ=60.0s`, `s=10.0s`, `buffer=60.0s`
- **Model**: `2-layer GCN`, `hidden_dim=32`, `residual_self=True`, `loss=weighted_ce`
- **Seeds evaluated**: `10`

## Evaluation Protocol
- Every flow is scored **once**, with its peak score over the overlapping windows that contain it (thresholds are calibrated the same way). `winlevel_*` columns keep the older per-window counting for comparison.
- Random Forest and gradient boosting receive the same host + edge features as the graph-free MLP. `(edge-only)` rows are the older edge-feature-only versions.
- Ablations are averaged over all seeds and paired by seed against the full model.
- Seeds share one chronological split, so spread and p-values reflect training randomness, not variation across data.

## Usage
```bash
python lateral_movement_gcn_advanced.py --nrows 50000 --n-seeds 10
python lateral_movement_gcn_advanced.py --csv path/to/netflow.csv --nrows 100000
python lateral_movement_gcn_advanced.py --synthetic --n-seeds 10
```

## Multi-Seed Model Comparison (F1-Calibrated)
```
                                model  n_seeds  f1cal_precision_mean  f1cal_recall_mean  f1cal_f1_mean  f1cal_f1_std  f1cal_pr_auc_mean  f1cal_mcc_mean  f1cal_fpr_pct_mean  f1cal_alerts_per_hr_mean
                        Random Forest       10              0.939191           1.000000       0.968610      0.006017           0.999637        0.966591            0.518293                206.666667
            XGBoost (HistGB fallback)       10              0.893051           1.000000       0.943245      0.017442           0.998845        0.940329            0.966463                217.555556
            Random Forest (edge-only)       10              0.969571           0.960687       0.965094      0.003847           0.990870        0.962341            0.240854                192.296296
XGBoost (HistGB fallback) (edge-only)       10              0.972090           0.957252       0.964557      0.008221           0.990389        0.961821            0.219512                191.111111
                         Proposed GCN       10              0.907537           0.996947       0.949722      0.022053           0.997049        0.946940            0.826220                213.555556
                       Graph-Free MLP       10              0.839839           0.984351       0.904813      0.031451           0.965592        0.900724            1.551829                228.740741
                                  GAT       10              0.884051           0.982061       0.929807      0.033430           0.929790        0.925699            1.057927                216.296296
                          E-GraphSAGE       10              0.959581           1.000000       0.979316      0.008080           0.993621        0.977899            0.338415                202.296296
```

## Paired Wilcoxon Tests (Proposed GCN vs. Baselines)
```
                                            comparison  n_seeds  delta_f1 f1_wins  f1_p_value  f1_effect_r  delta_pr_auc pr_auc_wins  pr_auc_p_value  pr_auc_effect_r
                        Proposed GCN vs. Random Forest       10 -0.018888    1/10    0.039062         -0.7     -0.002589        4/10        0.322266             -0.2
            Proposed GCN vs. XGBoost (HistGB fallback)       10  0.006477    6/10    0.625000          0.2     -0.001796        7/10        0.695312              0.4
            Proposed GCN vs. Random Forest (edge-only)       10 -0.015371    3/10    0.105469         -0.4      0.006179        9/10        0.083984              0.8
Proposed GCN vs. XGBoost (HistGB fallback) (edge-only)       10 -0.014835    3/10    0.130859         -0.4      0.006660        9/10        0.083984              0.8
                       Proposed GCN vs. Graph-Free MLP       10  0.044910   10/10    0.001953          1.0      0.031457        9/10        0.027344              0.8
                                  Proposed GCN vs. GAT       10  0.019915    5/10    0.275391          0.0      0.067259       10/10        0.001953              1.0
                          Proposed GCN vs. E-GraphSAGE       10 -0.029594    1/10    0.003906         -0.8      0.003427        2/10        0.375000             -0.5
```

## Generated Artifacts
- `model_comparison_summary.csv` & `model_comparison_per_seed.csv`: Multi-seed results (F1-calibrated & alert-budget-calibrated).
- `wilcoxon_tests.csv`: Paired Wilcoxon signed-rank p-values and effect sizes.
- `ablations.csv` & `ablations_per_seed.csv`: Feature, layer-count, loss, residual-path, and window-length ablations.
- `loao_generalization.csv`: Leave-one-attack-type-out unseen recall & PR-AUC.
- `scalability_benchmark.csv`: Latency, throughput, memory, and scaling exponent `beta`.
- `adversarial_robustness.csv`: Clean vs. adversarially augmented GCN under evasion.
- `drift_simulation.csv`: Concept-drift detection (`D1`/`D2`) and SOC-verdict replay recovery.
- `incidents_explained.json`: Aggregated host/time incidents with top deviating features & neighbor weights.
- `gcn_lateral_movement_checkpoint.pt`: Best GCN weights, fitted scalers, role map, and calibrated thresholds.
- `pr_curve.png`, `confusion_matrix.png`, `model_comparison.png`, `latency_scaling.png`: Evaluation plots.
