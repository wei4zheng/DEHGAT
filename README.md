# DEHGAT: Fusing a Dynamic Edge-Enhanced Heterogeneous Graph Attention Network with Gradient-Boosted Trees for Low-Label E-Payment Fraud Detection

Code for training, evaluating and fusing **DEHGAT** on **IEEE-CIS** (strict chronological split), **YelpChi** and **Amazon**, and for every baseline, ablation, out-of-time window, significance test and efficiency measurement reported in the paper.

## Repository layout

```text
DEHGAT/
├── configs/
│   ├── ieee_cis.yaml        # IEEE-CIS: strict-time dynamic graph, b = 12, +-10 input clipping, 12 x 300 steps
│   ├── amazon.yaml          # Amazon static multi-relational graph (budget 50)
│   └── yelpchi.yaml         # YelpChi static multi-relational graph (budget 50)
├── src/
│   ├── paths.py             # all data / output / checkpoint paths and the device choice (CUDA > MPS > CPU)
│   ├── dehgat/              # config loader, metrics, EMA, dataset loaders (IEEE-CIS, YelpChi, Amazon)
│   └── static_dehgat/       # DEHGAT model, graph builders and trainer (train_v42.py)
└── scripts/                 # baselines, low-label sweep, ablations, fusion, windows, efficiency, tests, figures
```

## Environment

Tested with Python 3.11-3.13 and PyTorch 2.x on CPU, CUDA and Apple MPS.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # for an NVIDIA GPU install the CUDA build of torch first (pytorch.org)
```

Every script picks CUDA if available, then MPS, then CPU; `train_v42.py` also accepts `--device`.

## Data

The datasets are public but are not redistributed here.

```text
data/
├── ieee_cis/
│   ├── train_transaction.csv      # Kaggle competition "ieee-fraud-detection" (accept the rules to download)
│   └── train_identity.csv
├── ieee_cis_processed/            # created automatically by the first IEEE-CIS training run
├── amazon/Amazon.mat              # DGL FraudAmazonDataset / CARE-GNN Amazon.mat
└── yelpchi/YelpChi.mat            # DGL FraudYelpDataset / CARE-GNN YelpChi.mat
```

Paths can be redirected without editing code:

```bash
export DEHGAT_DATA_DIR=/path/to/data
export DEHGAT_OUTPUT_DIR=/path/to/outputs          # default ./outputs
export DEHGAT_CACHE_DIR=/path/to/outputs/cache     # default <DEHGAT_OUTPUT_DIR>/cache
export DEHGAT_CKPT_DIR=/path/to/checkpoints        # default ./checkpoints
```

## Reproduction pipeline

Run from the repository root, in this order. Every file a later step reads is written by an earlier step.

### 1. Train the graph branch

```bash
# IEEE-CIS, all training labels (also builds data/ieee_cis_processed on the first run)
python src/static_dehgat/train_v42.py --config configs/ieee_cis.yaml --label-rate 1.0 --variants full
#   -> checkpoints/ieee_cis/full/seed_0/best_teacher_v42.pt, checkpoints/ieee_cis/summary_v42.json

# Input-clipping check of Section 4.7 (same model without the +-10 clipping, b = 12 and b = 50)
python src/static_dehgat/train_v42.py --config configs/ieee_cis.yaml --label-rate 1.0 --variants full \
    --feature-clip none --out checkpoints/ieee_cis_b12_noclip
python src/static_dehgat/train_v42.py --config configs/ieee_cis.yaml --label-rate 1.0 --variants full \
    --feature-clip none --history-candidates 50 --out checkpoints/ieee_cis_b50_noclip

# YelpChi and Amazon, 10% visible training labels (full model and supervised-only variant)
python src/static_dehgat/train_v42.py --config configs/yelpchi.yaml --label-rate 0.10
python src/static_dehgat/train_v42.py --config configs/amazon.yaml  --label-rate 0.10
```

### 2. IEEE-CIS candidate caches, exported scores and data statistics

```bash
python scripts/precompute_ieee_candidate_cache.py            # b = 12 (main model, baselines, low-label runs)
python scripts/precompute_ieee_candidate_cache.py --b 50     # only for the b = 50 clipping check

python scripts/export_ieee_dehgat_scores.py --tag b12c10     # full validation / test scores of the main model
python scripts/export_ieee_dehgat_scores.py --tag b12_noclip
python scripts/export_ieee_dehgat_scores.py --tag b50_noclip

python scripts/compute_data_graph_stats.py                   # Tables 3-5, test-window boundaries
```

### 3. Baselines, low-label sweep and ablations

```bash
python scripts/run_ieee_tabular_baselines.py                 # LR, RF, LightGBM, XGBoost (100%)
python scripts/run_ieee_graph_baselines.py                   # GraphSAGE, GAT, R-GCN, HGT, TGN (100%)
python scripts/run_ieee_lowlabel_and_ablations.py            # 1/5/10/20%: LightGBM, XGBoost, HGT, TGN, DEHGAT;
                                                             # 10% ablations; 100% static-graph control
#   parts can be run separately, e.g. --parts tabular graph
python scripts/run_ieee_100pct_wo_rel.py                     # 100% w/o relation types

python scripts/run_static_graph_baselines.py                 # YelpChi / Amazon: GCN, GAT, GraphSAGE, R-GCN, HGT, PC-GNN
python scripts/run_static_tabular_baselines.py               # YelpChi / Amazon: LR, MLP, RF, GBDT, GBDT + first-order graph statistics
```

### 4. Fusion, windows, significance tests, efficiency and figures

```bash
python scripts/eval_gbdt_dehgat_fusion.py                    # LightGBM/XGBoost + DEHGAT and LightGBM + HGT/TGN, all label ratios
python scripts/eval_fusion_ablations_and_windows.py          # fused ablations, input-clipping check, EMA, four test windows
python scripts/eval_static_gbdt_dehgat_fusion.py             # YelpChi / Amazon fusion
python scripts/benchmark_ieee_efficiency.py                  # latency, throughput, memory, prefix scaling
python scripts/evaluate_saved_results.py                     # consistency checks and summary tables
python scripts/eval_and_plot_bootstrap_fig7.py               # paired bootstrap + Holm tests
python scripts/generate_paper_figures.py                     # quick-look plots of the same numbers
```

The figures in the paper were drawn in Microsoft Visio from the numbers these scripts write; the matplotlib plots are only for checking the data.

### 5. Five-seed experiments of the revised paper (seeds 0-4)

The revised paper reports means and sample standard deviations over seeds 0-4. For each seed and label ratio, one nested stratified label mask is shared by all models; the seed also sets parameter initialisation and sampling. All graph models use the corrected time encoding (16 fixed frequencies, periods from 1 minute to 30 days); `DEHGAT_TIME_ENCODING=legacy` restores the encoding of the earlier single-seed runs.

```bash
python scripts/build_ieee_proxy_aggregates.py                # 75 label-free, time-respecting proxy aggregates (LightGBM-agg)
python scripts/run_ieee_multiseed.py --seeds 0 1 2 3 4       # LightGBM, LightGBM-agg, HGT, TGN, DEHGAT-Graph; 1/5/10/20/100%
python scripts/run_ieee_multiseed.py --seeds 0 1 2 3 4 --parts xgb
python scripts/run_ieee_multiseed.py --seeds 0 1 2 3 4 --parts lr rf sage gat rgcn --rates 1.0
python scripts/run_ieee_multiseed.py --seeds 0 1 2 3 4 --parts dehgat --ablations 0.01 0.10 1.0
python scripts/run_ieee_multiseed.py --seeds 0 1 2 3 4 --ablations 0.01 0.10 1.0 --only-ablations abl_static
python scripts/eval_ieee_multiseed.py                        # fusion (validation-selected, fixed 0.2, 1,000 validation labels),
                                                             # seed statistics, stratified bootstrap (B = 1000)
python scripts/eval_ieee_paper_tables.py                     # threshold metrics, confusion matrices, four test windows

# YelpChi and Amazon, 10% visible training labels, seeds 0-4
python src/static_dehgat/train_v42.py --config configs/yelpchi.yaml --seeds 0,1,2,3,4 --variants full,supervised_only --label-rate 0.1
python src/static_dehgat/train_v42.py --config configs/amazon.yaml  --seeds 0,1,2,3,4 --variants full,supervised_only --label-rate 0.1
python scripts/run_static_graph_baselines.py --seed 0        # repeat for seeds 1-4
python scripts/run_static_tabular_baselines.py --seed 0      # repeat for seeds 1-4
python scripts/eval_static_gbdt_dehgat_fusion.py --seeds 0 1 2 3 4
```

Outputs: `outputs/ieee_multiseed/seed_<s>/` (validation and test scores of every model), `outputs/ieee_multiseed/summary.json`, `outputs/ieee_multiseed/paper_tables.json`, and for the static datasets `outputs/static_fusion_verified_seed<s>.json`, `outputs/static_graph_baselines/`, `outputs/static_tabular_baselines/`.

## Paper tables and the scripts that produce them

Revised paper (five seeds, step 5). The single-seed scripts of steps 1-4 produced the earlier version and are kept for reference.

| Paper | Script(s) | Output under `outputs/` |
|---|---|---|
| Tables 3-5 (data, graph, label budgets) | `compute_data_graph_stats.py` | `data_graph_stats.json` |
| Table 6 (IEEE-CIS, all labels) | `run_ieee_multiseed.py`, `eval_ieee_multiseed.py`, `eval_ieee_paper_tables.py` | `ieee_multiseed/summary.json`, `ieee_multiseed/paper_tables.json` |
| Table 7, Figure 5 (label ratios) | `run_ieee_multiseed.py`, `eval_ieee_multiseed.py` | `ieee_multiseed/summary.json` |
| Table 8 (fused systems, fixed weight, 1,000 validation labels, LightGBM-agg, XGBoost) | `build_ieee_proxy_aggregates.py`, `run_ieee_multiseed.py`, `eval_ieee_multiseed.py` | `ieee_multiseed/summary.json` |
| Table 9 (ablations) | `run_ieee_multiseed.py --ablations`, `eval_ieee_multiseed.py` | `ieee_multiseed/summary.json` |
| Table 10, Figure 6 (four out-of-time segments) | `eval_ieee_paper_tables.py` | `ieee_multiseed/paper_tables.json` |
| Table 11 (efficiency, Apple M4 Pro) | `benchmark_ieee_efficiency.py` | `ieee_efficiency_benchmark.json` |
| Table 12 (YelpChi, Amazon) | `train_v42.py`, `run_static_graph_baselines.py`, `run_static_tabular_baselines.py`, `eval_static_gbdt_dehgat_fusion.py` | `static_graph_baselines/`, `static_tabular_baselines/`, `static_fusion_verified_seed<s>.json` |
| Table 13 (EMA teacher, pseudo-labels) | `run_ieee_multiseed.py`, `train_v42.py` | `ieee_multiseed/seed_<s>/dehgat_full_p<pct>.json`, `checkpoints/<dataset>/runs_v42.json` |
| Table A.2 (confusion matrices, seed 0) | `eval_ieee_paper_tables.py` | `ieee_multiseed/paper_tables.json` |

## Protocol notes

- **No leakage.** IEEE-CIS is split 60/20/20 at timestamp-group boundaries (`max(t_train) < min(t_val)`, `max(t_val) < min(t_test)`). Scalers, proxy statistics, fusion weights and F1 thresholds are fitted on training or validation data only and frozen before the test set is scored. Each transaction is scored with the history strictly before its timestamp.
- **Fusion.** `p = sigmoid((1 - alpha) * logit(p_tree) + alpha * logit(p_graph))`, `alpha` in `{0, 0.01, ..., 1}` chosen by validation AUPRC.
- **Hardware and seeds.** The accuracy results of the revised paper are means over seeds 0-4 run on an NVIDIA RTX 5060 Ti (PyTorch CUDA, step 5 above); the latency measurements were made on an Apple M4 Pro (PyTorch MPS). Tree models are deterministic and reproduce exactly. Graph models are not bit-for-bit reproducible across devices; the earlier single-seed MPS runs (steps 1-4) moved by up to 0.03 AUPRC for the low-label HGT and TGN baselines when rerun on CUDA. See `docs/REPRODUCTION_CHECK.md`.
- **Added for this release.** `export_ieee_dehgat_scores.py`, `run_static_tabular_baselines.py`, the low-label LightGBM + HGT / TGN fusion pairs and the `--parts` option were added when the code was prepared for publication; the earlier experiment folders held their outputs but not these scripts.
- **Time encoding.** The earlier single-seed runs used a frequency scale that made the sinusoidal time encoding effectively constant over the 30-day history. The five-seed runs use fixed periods from 1 minute to 30 days (`static_dehgat.model_v42.time_frequencies`); `DEHGAT_TIME_ENCODING=legacy` restores the old behaviour.

## License

MIT (see `LICENSE`).
