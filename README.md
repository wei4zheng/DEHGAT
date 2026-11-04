# DEHGAT: A Dynamic Edge-Enhanced Heterogeneous Graph Attention Network with Multi-granularity Semi-Supervised Learning for E-Payment Fraud Detection

DEHGAT is a Python implementation of a dynamic edge-enhanced heterogeneous graph attention network for fraud transaction detection under strict historical visibility and limited labels.

The project includes:

- transaction-centered heterogeneous graph construction;
- type-specific node encoders;
- relation, edge-attribute, and continuous-time attention;
- relation-level semantic fusion;
- teacher–student pseudo-label learning;
- local ego-subgraph consistency learning;
- time-ordered IEEE-CIS evaluation;
- low-label experiments on IEEE-CIS, YelpChi, and Amazon Fraud;
- AUPRC, AUROC, macro-F1, fraud-class metrics, Recall@FPR=1%, Brier score, and ECE;
- label-rate, ablation, rolling-window, calibration, and efficiency analyses.

## 1. Repository layout

```text
configs/                 Experiment settings
scripts/                 Dataset, training, analysis, and plotting commands
src/dehgat/data/         Dataset preparation and historical graph samplers
src/dehgat/models/       DEHGAT layers and tabular baselines
src/dehgat/training/     Losses, EMA teacher, and training loop
data/raw/                Local dataset files, excluded from version control
data/processed/          Prepared arrays and graph indexes
results/                 Metrics, predictions, figures, and checkpoints
tests/                   Lightweight checks for the core components
```

## 2. Environment

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[baselines,parquet,dev]"
```

The command-line scripts also add the local `src` directory automatically, so they can be inspected and run directly from a checkout.

## 3. Datasets

Raw dataset files are not committed to Git because they are large and have source-specific distribution terms. The downloader records file size, source, and SHA256 in `data/raw/download_manifest.json`.

### Original IEEE-CIS competition files

Use this path for the main 394-field protocol. A Kaggle account, accepted competition rules, and an API token are required.

```bash
pip install kaggle
python scripts/download_datasets.py --ieee-cis
python scripts/prepare_ieee_cis.py --config configs/ieee_cis.yaml
```

Expected files:

```text
data/raw/ieee_cis/train_transaction.csv
data/raw/ieee_cis/train_identity.csv
```

### Public IEEE-CIS processed table

A public processed Parquet table can be used when the competition files are unavailable.

```bash
python scripts/download_datasets.py --ieee-cis-hf
python scripts/prepare_ieee_cis.py --config configs/ieee_cis_hf.yaml
```

The public table contains derived calendar and aggregate fields. The supplied configuration removes calendar fields, historical fraud-rate fields, and aggregate fields that are incompatible with strict historical visibility. Results from this source must be identified as processed-table results rather than original 394-field results.

### YelpChi and Amazon Fraud

```bash
python scripts/download_datasets.py --yelpchi --amazon
```

Expected files:

```text
data/raw/yelpchi/YelpChi.mat
data/raw/amazon/Amazon.mat
```

The downloader tries SplitGNN, CARE-GNN, and DGL data mirrors in sequence.

## 4. Data preparation protocol

The IEEE-CIS preparation command:

- merges transaction and identity records by `TransactionID` for the original CSV source;
- applies configured aliases and removes unsafe engineered fields for the public Parquet source;
- uses a stable sort by `TransactionDT` and `TransactionID`;
- applies a 60%/20%/20% consecutive split;
- fits imputation, scaling, and frequency encoding on the training period only;
- creates card, address, email, device, and product proxy groups;
- writes split fraud counts, proxy counts, relation counts, and time-span statistics to `metadata.json`.

## 5. Model

For each node type \(\phi(v)\), the input encoder maps raw features to a common hidden space:

\[
h_v^{(0)} = \sigma\left(W_{\phi(v)}^{in}x_v + b_{\phi(v)}^{in}\right).
\]

For edge \((u,v,r)\), the attention score combines node representations, edge attributes, and the historical time gap:

\[
e_{uv}^{r,k,l} = \operatorname{LeakyReLU}\left(a_{r}^{k,l\top}
[W_{\phi(u)}^{k,l}h_u^l \Vert W_{\phi(v)}^{k,l}h_v^l
\Vert P_r^{k,l}z_{uv} \Vert T^{k,l}\psi(\Delta t_{uv})]\right).
\]

Attention is normalized inside each relation-specific historical neighborhood. Relation messages are fused with learned semantic weights, followed by a residual connection and layer normalization.

The training objective is

\[
\mathcal{L} = \mathcal{L}_{sup}
+ \lambda_{node}\mathcal{L}_{node}
+ \lambda_{sub}\mathcal{L}_{sub}.
\]

The teacher network follows an exponential moving average of the student network. The test period does not generate pseudo-labels or graph augmentations.

## 6. Main training command

```bash
python scripts/train.py --config configs/ieee_cis.yaml --label-rate 0.10 --seed 0
```

Public-table example:

```bash
python scripts/train.py --config configs/ieee_cis_hf.yaml --label-rate 0.10 --seed 0
```

Graph-review examples:

```bash
python scripts/train.py --config configs/yelpchi.yaml --label-rate 0.10 --seed 0
python scripts/train.py --config configs/amazon.yaml --label-rate 0.10 --seed 0
```

## 7. Experiment commands

```bash
python scripts/run_baselines.py --config configs/ieee_cis.yaml
python scripts/run_label_rates.py --config configs/ieee_cis.yaml
python scripts/run_ablation.py --config configs/ieee_cis.yaml
python scripts/run_rolling_windows.py --config configs/ieee_cis.yaml
python scripts/benchmark_efficiency.py --config configs/ieee_cis.yaml
python scripts/make_figures.py --results-dir results/ieee_cis
```

Each run writes prediction probabilities and labels before aggregate metrics are calculated. Classification thresholds are selected on the validation period and frozen for test evaluation.

## 8. Baselines and analyses

The experiment drivers cover:

- logistic regression, random forest, LightGBM, and XGBoost;
- GCN-style, GraphSAGE-style, GAT-style, R-GCN-style, HGT-style, and temporal graph variants;
- relation, edge-attribute, time-encoding, static-graph, homogeneous-graph, and semi-supervised ablations;
- 1%, 5%, 10%, 20%, and 100% visible-label settings;
- rolling out-of-time windows;
- parameter count, peak memory, model latency, end-to-end latency, and throughput.

## 9. Software checks

```bash
pytest
python scripts/train.py --config configs/smoke.yaml
```

The included `results/smoke` directory comes from a small synthetic dataset. It is a software check, not a scientific result for IEEE-CIS, YelpChi, or Amazon.

## 10. Documentation

- `docs/DATASET_MANIFEST.md` lists source routes and expected files.
- `docs/MODEL_SPECIFICATION.md` records equations and the main parameter values.
- `docs/EXPERIMENT_PROTOCOL.md` explains split, masking, and evaluation rules.
- `docs/RESULTS_GUIDE.md` describes generated files and experiment families.
- `docs/DATA_AVAILABILITY.md` provides a data availability statement.
