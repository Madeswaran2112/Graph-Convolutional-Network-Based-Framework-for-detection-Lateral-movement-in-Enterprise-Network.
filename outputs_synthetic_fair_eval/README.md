# Lateral Movement GCN Advanced Framework — Outputs

## Run Configuration
- **Data source**: `synthetic:synthetic`
- **Rows loaded**: `50000`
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
                        Random Forest       10              0.993218           0.883333       0.933613      0.034235           0.998038        0.934721            0.014215                 22.147465
            XGBoost (HistGB fallback)       10              0.940179           0.990000       0.964071      0.011608           0.989628        0.963821            0.135039                 26.211982
            Random Forest (edge-only)       10              0.965590           0.936667       0.950599      0.019801           0.994636        0.949845            0.071073                 24.138249
XGBoost (HistGB fallback) (edge-only)       10              0.940179           0.990000       0.964071      0.011608           0.986635        0.963821            0.135039                 26.211982
                         Proposed GCN       10              1.000000           0.820000       0.899639      0.041858           1.000000        0.903093            0.000000                 20.405530
                       Graph-Free MLP       10              1.000000           0.850000       0.917006      0.048008           0.999892        0.919553            0.000000                 21.152074
                                  GAT       10              1.000000           0.943333       0.970213      0.027194           0.998820        0.970366            0.000000                 23.474654
                          E-GraphSAGE       10              0.981048           0.996667       0.988575      0.013336           1.000000        0.988474            0.042644                 25.299539
```

## Paired Wilcoxon Tests (Proposed GCN vs. Baselines)
```
                                            comparison  n_seeds  delta_f1 f1_wins  f1_p_value  f1_effect_r  delta_pr_auc pr_auc_wins  pr_auc_p_value  pr_auc_effect_r
                        Proposed GCN vs. Random Forest       10 -0.033975    2/10    0.109375         -0.4  1.961516e-03       10/10        0.001953              1.0
            Proposed GCN vs. XGBoost (HistGB fallback)       10 -0.064433    1/10    0.003906         -0.8  1.037201e-02       10/10        0.001953              1.0
            Proposed GCN vs. Random Forest (edge-only)       10 -0.050960    1/10    0.019531         -0.8  5.364202e-03       10/10        0.001953              1.0
Proposed GCN vs. XGBoost (HistGB fallback) (edge-only)       10 -0.064433    1/10    0.003906         -0.8  1.336484e-02       10/10        0.001953              1.0
                       Proposed GCN vs. Graph-Free MLP       10 -0.017367    1/10    0.093750         -0.5  1.075269e-04        1/10        1.000000              0.1
                                  Proposed GCN vs. GAT       10 -0.070575    0/10    0.003906         -0.9  1.180355e-03        7/10        0.015625              0.7
                          Proposed GCN vs. E-GraphSAGE       10 -0.088936    0/10    0.001953         -1.0 -6.661338e-17        0/10        1.000000              0.0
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
