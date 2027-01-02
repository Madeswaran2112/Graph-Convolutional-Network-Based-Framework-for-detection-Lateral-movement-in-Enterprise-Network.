# Lateral Movement Detection with Graph Convolutional Networks

A leakage-free, graph-based Network Intrusion Detection System (NIDS) that converts NetFlow telemetry into overlapping sliding-window host graphs and classifies individual flows with a two-layer edge-level Graph Convolutional Network (GCN). Includes a reproducible multi-seed CLI benchmark suite, a built-in synthetic enterprise testbed, and a dark-themed Streamlit SOC dashboard capable of streaming multi-gigabyte NetFlow captures.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch-Geometric-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.61-ff4b4b)
![Task](https://img.shields.io/badge/Task-Edge%20Classification-green)

---

## Table of Contents

1. [Overview](#overview)
2. [Datasets](#datasets)
3. [Architecture](#architecture)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Streamlit Dashboard](#streamlit-dashboard)
8. [Results](#results)
9. [Studies Included](#studies-included)
10. [Known Limitations](#known-limitations)
11. [Troubleshooting](#troubleshooting)
12. [Citation](#citation)
13. [Authors](#authors)

---

## Overview

Conventional flow-level classifiers inspect each NetFlow record in isolation. Lateral movement, however, is inherently relational: an intruder hops from workstation to server to domain controller using legitimate administrative protocols (SMB, WMI, RDP, WinRM, SSH), leaving behind multi-hop communication patterns that only become clear on a host graph.

This framework:
- Converts streaming NetFlow telemetry into time-ordered, overlapping sliding-window directed host graphs.
- Enriches edges and hosts with lateral-movement signals including administrative port usage, communication novelty, host fan-out, failure ratio, and time-respecting chain depth computed via dynamic programming.
- Enforces strict temporal integrity through chronological `60/20/20` splits, a `60 s` split-boundary buffer, train-only feature scaling, and strictly causal trailing history.
- Benchmarks the proposed GCN against Random Forest, gradient boosting, a graph-free MLP, GAT, and E-GraphSAGE on 8 generated enterprise networks and on NF-UNSW-NB15-v3, with paired Wilcoxon signed-rank tests. The tabular and graph-free baselines receive the same host and edge features as the GCN, and every flow is scored once.
- Asks when graph structure helps rather than assuming it does. On simulated lateral movement, host-context features help the tabular models on every network, but graph layers add no measurable benefit on top. On UNSW-NB15, graph layers do help and E-GraphSAGE has the highest F1 (see [Results](#results)).
- Calibrates both F1-maximising and alert-budget operating thresholds, aggregates alerts into chronological incidents with feature-deviation and neighbour-weight explanations, and tests drift recovery and problem-space evasion.

---

## Datasets

### NF-UNSW-NB15-v3 (Primary Public Benchmark)

`NF-UNSW-NB15-v3` is the NetFlow v3 edition of UNSW-NB15 enriched with millisecond timestamps (`FLOW_START_MILLISECONDS`) and temporal inter-arrival statistics.

| Resource | Link |
|---|---|
| Download page (all NetFlow v3 datasets) | https://staff.itee.uq.edu.au/marius/NIDS_datasets |
| Dataset record & DOI | https://doi.org/10.48610/6e0eda1 |
| Direct file download (UQ RDM) | https://rdm.uq.edu.au/files/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f |
| Research Data Australia record | https://researchdata.edu.au/nf-unsw-nb15-v3/3485172 |
| Dataset paper (arXiv) | https://arxiv.org/abs/2503.04404 |
| Original UNSW-NB15 project page | https://research.unsw.edu.au/projects/unsw-nb15-dataset |

**Setup:** Download `NF-UNSW-NB15-v3.csv` (`~550.6 MB` extracted) from the UQ NIDS page and place it in a sibling `dataset/` directory or pass its path with `--csv`. Archive `*Features*.csv` schema files are skipped automatically.

### CSE-CIC-IDS2018 (Public Benchmark Reference)

Evaluated in the accompanying manuscript as a dataset-suitability and distribution-shift benchmark (844,710 cleaned flows across 10 daily CSV files; contains generic intrusion labels rather than lateral-movement hops, and 9 of 10 files omit IP endpoints):

| Resource | Link |
|---|---|
| Kaggle CSV distribution (CC BY 4.0) | https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv |

### Synthetic Enterprise Testbed (`--synthetic`)

Because `NF-UNSW-NB15-v3` covers generic attack categories (`Exploits`, `Fuzzers`, `Generic`, `Reconnaissance`, `Shellcode`) without multi-hop internal pivoting (`max_chain_depth = 0`), the pipeline includes a built-in synthetic enterprise network generator (18 internal hosts + 24 external peers over 6 simulated hours, `7,332` flows, `1.80%` malicious):

| Scenario | Pattern |
|---|---|
| `S1` | SMB single-hop client-to-server execution |
| `S2` | Multi-hop pivot chain to the domain controller |
| `S3` | Credential-reuse spread across workstations (RDP / WinRM) |
| `S4` | Low-and-slow pivoting spaced across windows |
| `S5` | Fan-out discovery scan followed by targeted hops |

- **Several networks (`--n-networks K`):** Changing the seed only redraws traffic on the same 18 hosts. This option also varies the number of workstations, servers, external peers, and benign flows.
- **Attack sizes (`--attack-jitter S`):** By default `S2`–`S5` flows use fixed sizes, so a lookup table of byte counts seen in training catches `24` of the `30` test attacks with no false alarms. This option adds log-normal variation, after which the same lookup catches none. Use `0.5` for model comparisons.

---

## Architecture

```mermaid
flowchart LR
    A[NetFlow CSV / ZIP / Synthetic] --> B[Schema auto-detection and normalization]
    B --> C[Chronological 60/20/20 split + 60 s buffer]
    C --> D[Sliding-window graph snapshots]
    D --> E[11 Edge + 14 Node causal features]
    E --> F[StandardScaler fit on train only]
    F --> G[2-layer GCNConv + residual self-path]
    G --> H["Edge head on [z_u || z_v || x_f]"]
    H --> I[Validation F1 & alert-budget calibration]
    I --> J[Incidents, explanations, and SOC dashboard]
```

- **Ingestion & Normalization:** `discover_netflow_source` and `load_and_normalize_netflow` resolve NetFlow v2/v3/CICFlowMeter columns (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_DST_PORT`, `PROTOCOL`, `IN/OUT_BYTES`, `IN/OUT_PKTS`, `TCP_FLAGS`, `FLOW_DURATION_MILLISECONDS`, `FLOW_START_MILLISECONDS`, `Label`, `Attack`), sanitize infinities/overflows, and sort flows chronologically.
- **Leakage-Free Windowing:** Windows (`Δ = 60 s`, `stride = 10 s`) never cross split boundaries (`60 s` exclusion buffer). Message-passing graphs collapse parallel edges with `A_uv = log(1 + count(u -> v))`, while trailing-history features (`is_new_pair`, `novelty`, `cold_start`) only read timestamps strictly before `window_start`.
- **Edge Features (11):** `proto_tcp`, `admin_port`, `log_duration`, `log_in_bytes`, `log_out_bytes`, `log_in_pkts`, `log_out_pkts`, `n_tcp_flags`, `log_pkt_size`, `log_rate`, `is_new_pair`.
- **Node Features (14):** `log_in_deg`, `log_out_deg`, `log_fanout`, `log_admin_out`, `log_bytes_mean`, `log_bytes_var`, `fail_ratio`, `novelty`, `cold_start`, time-ordered DP `chain_depth`, and training-inferred role one-hots (`role_ws`, `role_srv`, `role_dc`, `role_ext`).
- **Model & Optimization:** Two-layer `GCNConv` encoder with an optional residual self-feature projection (`--no-residual-self` to disable) and a directed edge MLP head on `[z_u || z_v || x_f]`. Trained with class-weighted cross-entropy (`--loss focal` optional), Adam (`lr = 2e-3`, `weight_decay = 5e-4`), gradient clipping at `2.0`, and early stopping on validation malicious F1.
- **Comparators:** Random Forest, XGBoost (falls back to `HistGradientBoostingClassifier` when `xgboost` is absent), and a Graph-Free MLP, all on the same host + edge features (`[x_u || x_v || x_f]`), plus GAT and E-GraphSAGE. `(edge-only)` rows are Random Forest and gradient boosting without the host features.
- **Flow-level scoring:** A flow appears in several overlapping windows, so its peak score across them is used and it is counted once, both for threshold calibration and for testing.
- **Alert threshold:** The F1 threshold is chosen on validation data and placed halfway between the lowest alerted score and the next score below it. The saved checkpoint is the seed with the best validation F1.

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml                    # Dark SOC theme and 6000 MB upload limit
├── .gitignore
├── requirements.txt
├── README.md
├── app.py                             # 7-tab Streamlit SOC dashboard (chunked streaming)
├── live_replay.py                     # Timed replay of held-out flows for the dashboard
├── lateral_movement_gcn_advanced.py   # Main CLI training, benchmark, and evaluation suite
├── EdgeLvlGCNClassifier.py            # Earlier standalone edge-level GCN prototype
├── GCNtraining2.py                    # Earlier node-level GCN prototype
├── RandomForestOnNetflow.py           # Earlier Random Forest baseline
├── outputs_synthetic_networks_varied/ # Current synthetic comparison: 8 networks, varied attack sizes
├── outputs_synthetic_networks_fixed/  # Same 8 networks with the original fixed attack sizes
├── outputs_unsw_midpoint/             # Current 10-seed UNSW-NB15-v3 comparison & checkpoint
├── outputs_unsw_fair_eval/            # UNSW-NB15-v3 ablations & other studies (earlier threshold)
│   ├── gcn_lateral_movement_checkpoint.pt
│   ├── model_comparison_summary.csv
│   ├── model_comparison_per_seed.csv
│   ├── wilcoxon_tests.csv
│   ├── ablations.csv
│   ├── ablations_per_seed.csv
│   ├── loao_generalization.csv
│   ├── adversarial_robustness.csv
│   ├── drift_simulation.csv
│   ├── scalability_benchmark.csv
│   ├── incidents_explained.json
│   ├── summary_report.json
│   └── *.png
├── outputs_synthetic_fair_eval/       # Single-network, fixed-size synthetic studies (same files)
├── outputs_unsw_subset/               # Superseded: earlier per-window scoring, kept for reference
└── outputs_synthetic_testbed/         # Superseded: earlier per-window scoring, kept for reference
```

---

## Installation

```powershell
git clone https://github.com/Madeswaran2112/project-phase1.git
cd project-phase1

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

If you want native `XGBClassifier` instead of the automatic `HistGradientBoostingClassifier` fallback:

```powershell
pip install xgboost
```

> Install the PyTorch and PyTorch Geometric wheels matching your Python and CUDA/CPU environment if the default wheel resolution needs a specific index URL.

---

## Usage

### Run on `NF-UNSW-NB15-v3` (auto-detected or explicit path)

```powershell
python lateral_movement_gcn_advanced.py --csv ../dataset/dataset1/NF-UNSW-NB15-v3.csv --nrows 20000 --n-seeds 10 --skip-ablations --skip-loao --skip-scalability --skip-adversarial --skip-drift --output-dir outputs_unsw_midpoint
python lateral_movement_gcn_advanced.py --csv path/to/NF-UNSW-NB15-v3.csv --nrows 50000
```

### Run on the Synthetic Multi-Hop Testbed

```powershell
# Model comparison on 8 networks with varied attack sizes (recommended)
python lateral_movement_gcn_advanced.py --synthetic --n-networks 8 --n-seeds 5 --jobs 2 --attack-jitter 0.5 --output-dir outputs_synthetic_networks_varied

# All studies on a single network
python lateral_movement_gcn_advanced.py --synthetic --n-seeds 10 --jobs 2 --attack-jitter 0.5 --output-dir outputs_synthetic_single
```

### Common CLI Flags

| Flag | Description |
|---|---|
| `--csv PATH` | Path to `.csv`, `.zip`, or `archive.zip::member.csv` |
| `--nrows N` | Number of rows to load (`<= 0` reads the entire file) |
| `--synthetic` | Run the built-in multi-hop enterprise testbed |
| `--loss focal` | Switch from class-weighted cross-entropy to focal loss (`gamma = 2.0`) |
| `--no-residual-self` | Disable the residual self-feature projection in the GCN encoder |
| `--n-seeds K` | Number of random seeds for the model comparison, ablations, and Wilcoxon tests |
| `--n-networks K` | With `--synthetic`: compare models across `K` different networks (model comparison only) |
| `--attack-jitter S` | With `--synthetic`: spread of attack flow sizes and durations (`0` keeps the fixed sizes) |
| `--jobs J` | Parallel worker processes for ablations and multi-network runs (each needs roughly 0.6 GB of RAM) |

Run `python lateral_movement_gcn_advanced.py --help` for the complete list of options.

---

## Streamlit Dashboard

Launch from the repository root so Streamlit loads `.streamlit/config.toml`:

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

### Handling Multi-Gigabyte NetFlow Files (up to 6 GB)

`.streamlit/config.toml` raises `maxUploadSize = 6000`, and the dashboard supports three input modes:
- **Local File Stream (Recommended for 1–6 GB files):** Reads the CSV in chunks via PyArrow or `pandas.read_csv(..., chunksize=...)` with a progress bar and bounded score reservoirs, keeping RAM usage low.
- **File Uploader (Fallback for smaller CSVs):** Best kept for smaller files because Streamlit's uploader buffers uploaded bytes in memory.
- **Synthetic Enterprise Testbed:** Generates and scores the 6-hour S1–S5 testbed on the fly.

> **Note:** The dashboard reads its saved results and checkpoints from `outputs_unsw_fair_eval` and `outputs_synthetic_fair_eval`. Pick the bundle that matches your telemetry: the UNSW checkpoint does not transfer to the synthetic testbed. Its synthetic bundle is the earlier single-network, fixed-size run, and its benchmark tabs do not show the current comparison. Live inference scores can include flows the checkpoint was trained on, so quote the numbers under [Results](#results) instead.

### Dashboard Tabs
1. **Live GCN Inference:** Real checkpoint scoring, PR-AUC/F1/MCC/FPR, out-of-sample live RF comparison, score distribution, and downloadable alert CSV.
2. **Attack Path Graph:** Interactive PyVis directed host topology highlighting flagged edges and host roles.
3. **10-Seed & Wilcoxon:** Multi-seed boxplots, summary metrics, and paired Wilcoxon tests.
4. **Ablations, LOAO & Scale:** Component/window ablations, unseen-attack recall, and CPU latency/memory scaling.
5. **Evasion & Drift:** Clean vs. adversarially augmented GCN F1 and Algorithm-3 drift recovery.
6. **Incidents & Reports:** Chronological incident path explorer with feature z-deviations, normalized GCN neighbour weights, and downloadable JSON/CSV reports.
7. **Live Replay:** Plays recorded, labelled flows at their original timing (or 10×, 60×, 300×) and scores the last 60 seconds of traffic every 10 seconds.

> **Live Replay is not live capture.** It plays only the held-out test period of the data the selected checkpoint was trained on, and each score uses only flows that have already arrived. Features come from the training code, so scores match the batch pipeline. Two simplifications: a flow arrives at its recorded start time, whereas a real NetFlow exporter sends it when the flow ends; and a flow is rescored while it stays in the window, so a few alerts come up to a minute late. Starting just before the first attack skips earlier benign traffic, so quote the numbers under [Results](#results) instead.

---

## Results

Each flow is scored once, and all baselines get the same host + edge features unless marked `(edge-only)`. `xgboost` was not installed, so the gradient-boosted comparator is `HistGradientBoostingClassifier` (HistGB).

**Main findings**
- **Simulated lateral movement:** Host-context features improved both tabular models on all 8 networks. Graph layers added no measurable benefit: the GCN and the Graph-Free MLP are level, and no model with host features clearly beats the others.
- **UNSW-NB15 (general attacks):** Graph layers did help. The GCN beat the Graph-Free MLP in `10/10` seeds, and E-GraphSAGE had the highest F1. The GCN did not beat Random Forest.

| Effect of adding host features (F1) | 8 synthetic networks | UNSW-NB15 (10 seeds) |
|---|---|---|
| Random Forest | `+0.066` (`8/8`, `p = 0.008`) | `+0.004` (`7/10`, `p = 0.047`) |
| HistGB | `+0.062` (`8/8`, `p = 0.008`) | `-0.021` (`2/10`, `p = 0.010`) |

> **Corrections to earlier versions:** The GCN does not beat Random Forest and HistGB on UNSW-NB15 once flows are counted once and baselines get host features. The claims that the GCN is weakest, and E-GraphSAGE best, on synthetic data came from a single network and do not hold across 8.

### A. Synthetic Lateral Movement (8 networks, varied attack sizes)

8 networks with 5 seeds each; `12,878` test flows, `240` malicious (`30` per network). Seeds are averaged within each network, so the network is the unit of comparison.

| Model | F1 (mean ± SD over networks) | Worst network F1 | Precision | Recall | PR-AUC | FPR (%) | F1 with fixed attack sizes |
|---|---|---|---|---|---|---|---|
| E-GraphSAGE | 0.957 ± 0.033 | 0.912 | 0.948 | 0.969 | 0.993 | 0.11 | 0.971 |
| Graph-Free MLP | 0.956 ± 0.025 | 0.924 | 0.963 | 0.951 | 0.989 | 0.07 | 0.953 |
| **Proposed GCN** | 0.955 ± 0.027 | 0.917 | 0.951 | 0.963 | 0.992 | 0.10 | 0.957 |
| HistGB | 0.942 ± 0.040 | 0.872 | 0.946 | 0.941 | 0.988 | 0.11 | 0.955 |
| Random Forest | 0.941 ± 0.045 | 0.849 | 0.918 | 0.969 | 0.991 | 0.18 | 0.968 |
| GAT | 0.938 ± 0.047 | 0.851 | 0.924 | 0.956 | 0.987 | 0.16 | 0.965 |
| HistGB (edge-only) | 0.880 ± 0.043 | 0.808 | 0.871 | 0.896 | 0.959 | 0.27 | 0.956 |
| Random Forest (edge-only) | 0.875 ± 0.064 | 0.760 | 0.854 | 0.910 | 0.960 | 0.33 | 0.968 |

With fixed attack sizes (last column), Random Forest scores the same with and without host features, because the sizes alone give most attacks away.

Paired Wilcoxon tests (`Proposed GCN` F1 vs. baselines, 8 networks):

| Baseline | F1 difference | Networks | p |
|---|---|---|---|
| Graph-Free MLP | `0.000` | `4` won, `4` lost | `1.000` |
| E-GraphSAGE | `-0.002` | `4` won, `4` lost | `0.945` |
| GAT | `+0.018` | `5` won, `3` lost | `0.250` |
| Random Forest | `+0.014` | `3` won, `4` lost | `0.688` |
| HistGB | `+0.014` | `6` won, `2` lost | `0.312` |

### B. Public Benchmark Subset — `NF-UNSW-NB15-v3` (`20,000` flows)

Test split: `3,542` unique flows, `262` malicious.

| Model | Precision | Recall | F1 (mean ± SD) | PR-AUC | MCC | FPR (%) | False alerts/hr |
|---|---|---|---|---|---|---|---|
| E-GraphSAGE | 0.960 | 1.000 | 0.979 ± 0.008 | 0.994 | 0.978 | 0.34 | 8.22 |
| Random Forest | 0.939 | 1.000 | 0.969 ± 0.006 | 1.000 | 0.967 | 0.52 | 12.59 |
| Random Forest (edge-only) | 0.970 | 0.961 | 0.965 ± 0.004 | 0.991 | 0.962 | 0.24 | 5.85 |
| HistGB (edge-only) | 0.972 | 0.957 | 0.965 ± 0.008 | 0.990 | 0.962 | 0.22 | 5.33 |
| **Proposed GCN** | 0.908 | 0.997 | 0.950 ± 0.022 | 0.997 | 0.947 | 0.83 | 20.07 |
| HistGB | 0.893 | 1.000 | 0.943 ± 0.017 | 0.999 | 0.940 | 0.97 | 23.48 |
| GAT | 0.884 | 0.982 | 0.930 ± 0.033 | 0.930 | 0.926 | 1.06 | 25.70 |
| Graph-Free MLP | 0.840 | 0.984 | 0.905 ± 0.031 | 0.966 | 0.901 | 1.55 | 37.70 |

Paired Wilcoxon tests (`Proposed GCN` F1 vs. baselines, 10 seeds):

| Baseline | F1 difference | Seeds won by GCN | p |
|---|---|---|---|
| Graph-Free MLP | `+0.045` | `10/10` | `0.002` |
| E-GraphSAGE | `-0.030` | `1/10` | `0.004` |
| GAT | `+0.020` | `5/10` | `0.275` |
| Random Forest | `-0.019` | `1/10` | `0.039` |
| HistGB | `+0.006` | `6/10` | `0.625` |

| Model Comparison (UNSW-NB15, 10 Seeds) | Precision-Recall Curves (UNSW-NB15, last seed) | CPU Latency & Memory Scaling |
| :---: | :---: | :---: |
| ![Model Comparison](outputs_unsw_midpoint/model_comparison.png) | ![PR Curve](outputs_unsw_midpoint/pr_curve.png) | ![Latency Scaling](outputs_unsw_fair_eval/latency_scaling.png) |

---

## Studies Included

> **Warning:** The synthetic results in this section come from **one network with fixed attack sizes**, which models can partly memorise, and all of them predate the current alert threshold. Do not quote them as evidence of lateral movement detection until they are rerun with `--attack-jitter`.

Ablations are averaged over 10 seeds and paired by seed against the full GCN. The unseen-attack, evasion, and drift studies use a single seed, so treat them as indicative.

| Ablation (F1 change vs. full GCN) | UNSW-NB15 | Synthetic |
|---|---|---|
| Without graph structure (MLP) | `-0.044` (`p = 0.037`) | `+0.031` (`p = 0.383`) |
| Without lateral-movement features | `-0.015` (`p = 0.049`) | `+0.085` (`p = 0.004`) |
| Without residual self-path | `-0.042` (`p = 0.375`) | `+0.070` (`p = 0.004`) |
| Without edge features in the head | `-0.045` (`p = 0.014`) | `-0.208` (`p = 0.002`) |

Only the edge features in the head help on both datasets. The p-values are not corrected for multiple comparisons, so those near `0.05` are borderline. Window lengths, layer counts, and focal loss are in `ablations.csv`.

| Study | Artifact | Key Observation |
|---|---|---|
| Leave-one-attack-type-out (LOAO) | `loao_generalization.csv` | Synthetic recall on unseen scenarios fell for `S4_LowAndSlow` (`1.000 -> 0.000`, 4 test flows) and `S5_FanOut_Scan` (`0.750 -> 0.500`, 8 test flows); UNSW `Exploits` fell from `0.988` to `0.929` |
| Problem-space evasion & augmentation | `adversarial_robustness.csv` | Synthetic `port_blend_100` cut clean GCN F1 from `0.868` to `0.065`, and adversarial augmentation reached `0.984`. On UNSW, `feature_mimicry` cut F1 from `0.927` to `0.522`, and augmentation barely helped (`0.575`) |
| Concept drift & SOC retraining | `drift_simulation.csv` | Synthetic F1 fell from `0.909` to `0.246` after drift, and SOC-verdict replay restored `0.800` (`0.69%` FPR) |
| CPU scalability (Zipf graphs up to `50k` nodes / `500k` edges) | `scalability_benchmark.csv` | On the largest graph, GCN build + inference took `574 ms` (GAT `679 ms`, Graph-Free MLP `224 ms`) with `49.8 MB` traced peak memory. Earlier runs measured `360–377 ms`, so timings vary with machine load |
| Incident aggregation & explanations | `incidents_explained.json` | Ranked host/time incidents with top standardized feature deviations and normalised neighbour weights |

---

## Known Limitations

- **UNSW-NB15 is non-lateral-movement:** `NF-UNSW-NB15-v3` was generated in a lab and contains generic intrusion classes (`max_chain_depth = 0`), so multi-hop behavior is only exercised in `--synthetic`.
- **Attacker hosts are separable on UNSW-NB15:** In the 20k subset, all `1,800` attack flows come from four source IPs that send no benign traffic. Models never see raw IPs, but high scores may partly reflect recognising those hosts' behaviour.
- **Synthetic lateral movement only:** The 8 networks share one traffic generator and five scripted attack patterns, so they show consistency across layouts, not performance on real intrusions.
- **One split on UNSW-NB15:** All 10 seeds share the same chronological split, so SDs and p-values reflect training randomness, not variation across networks or time periods.
- **No correction for multiple comparisons:** p-values are reported as they are, so treat those near `0.05` as borderline.
- **Older checkpoints:** Checkpoints and confusion matrices in the `*_fair_eval` folders were chosen by test F1 and are optimistic. `outputs_unsw_midpoint` uses validation F1.
- **Unseen attack techniques:** Supervised edge classification struggles to generalize zero-shot to attack strategies withheld from training (LOAO results above) and benefits from periodic purple-team replay.
- **Short UNSW pre-drift slice:** In the 20k UNSW subset drift test, the pre-drift period contained no attack flows (`83` benign flows), so there is no pre-drift F1 to compare with. Post-drift F1 was `0.619` (`7.24%` FPR) before retraining and `0.969` after.
- **Gradient-boosting fallback:** When `xgboost` is absent, `HistGradientBoostingClassifier` runs as a labelled fallback.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| Upload fails above 200 MB | Launch `streamlit run app.py` from inside the folder containing `.streamlit/config.toml` (`maxUploadSize = 6000`). |
| Browser slows down on multi-GB files | Switch from file upload to **Local File Stream** in the sidebar to stream chunks directly from disk. |
| `ModuleNotFoundError: torch_geometric` | Install PyTorch Geometric wheels matching your Python and PyTorch version. |
| `XGBoost (HistGB fallback)` shown in tables | Run `pip install xgboost` if you want native `XGBClassifier` results. |

---

## Citation

If you use the `NF-UNSW-NB15-v3` dataset, please cite:

- Luay, M., Layeghy, S., Sarhan, M., Hoseininoorbin, S., Moustafa, N., & Portmann, M. (2025). *NF-UNSW-NB15-v3*. The University of Queensland. Dataset. https://doi.org/10.48610/6e0eda1
- Luay, M. et al. (2025). *Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems*. arXiv:2503.04404. https://arxiv.org/abs/2503.04404

Original UNSW-NB15 dataset by Moustafa & Slay (2015): https://research.unsw.edu.au/projects/unsw-nb15-dataset.

---

## Authors

P. Sundaravadivel · G. Abinaya · S. Harisha · M. Madeswaran · V. Guru Raghav Ponjeevith
Saveetha Engineering College, Chennai, Tamil Nadu, India
