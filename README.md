# DEHGAT: A Dynamic Edge-Enhanced Heterogeneous Graph Attention Network for E-Payment Fraud Detection

DEHGAT is a Python implementation of a dynamic edge-enhanced heterogeneous graph attention network
for fraud transaction detection under strict historical visibility and limited labels.

The repository contains the code used for data preparation, training, evaluation, ablations and
efficiency benchmarking. Everything below is about **how to install, prepare data and run** it.

## 1. Repository layout

```text
configs/                 Experiment settings (amazon / yelpchi / ieee_cis / ieee_cis_hf / smoke)
scripts/                 Dataset, training, analysis, and plotting commands
src/dehgat/data/         Dataset preparation and graph construction
src/dehgat/models/       DEHGAT layers and tabular baselines
src/dehgat/training/     Losses, EMA teacher, and training loop
data/raw/                Local dataset files, excluded from version control
data/processed/          Prepared arrays, splits, and graph statistics cache
results/                 Metrics, predictions, and checkpoints
tests/                   Lightweight checks for the core components
```

## 2. Environment

Python 3.10 or later is recommended, with `torch>=2.1`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[baselines,parquet,dev]"
```

Apple-silicon users can set `device: mps` in the config; the time encoder falls back to float32
phases on MPS. The command-line scripts add the local `src` directory automatically, so they can be
inspected and run directly from a checkout.

## 3. Datasets

Raw dataset files are not committed to Git because they are large and have source-specific
distribution terms. The downloader records file size, source, and SHA256 in
`data/raw/download_manifest.json`.

### Original IEEE-CIS competition files

Use this path for the main 394-field protocol. A Kaggle account, accepted competition rules, and an
API token are required.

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

The public table contains derived calendar and aggregate fields. The supplied configuration removes
calendar fields, historical fraud-rate fields, and aggregate fields that are incompatible with strict
historical visibility. This source is **not** interchangeable with the original 394-field competition
table.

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

YelpChi and Amazon are read directly from the `.mat` files; their relation matrices
(`net_rur` / `net_rsr` / `net_rtr` and `net_upu` / `net_usu` / `net_uvu`) are used as given, and the
60%/20%/20% stratified split is drawn from `dataset.train_ratio` / `validation_ratio` / `test_ratio`.

## 5. Main training command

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

Each run writes `best_teacher.pt`, `training_history.json`, `validation_metrics.json`,
`test_metrics.json`, `run_summary.json`, and the two prediction archives under
`<output_dir>/seed_<seed>/`.

## 6. Experiment commands

```bash
# label-rate sweep (uses training.seeds)
python scripts/run_label_rates.py --config configs/amazon.yaml

# ablations: full / no_node_ssl / no_subgraph_ssl / no_vicreg / supervised_only / budget_10
python scripts/run_ablation.py --config configs/amazon.yaml

# table-only baselines on the same split and the same visible-label mask
python scripts/run_baselines.py --config configs/amazon.yaml

# efficiency (sampling vs inference vs end-to-end)
python scripts/benchmark_efficiency.py --config configs/ieee_cis.yaml --batch-size 1

# figures from a saved prediction archive
python scripts/make_figures.py --predictions results/amazon/seed_0/test_predictions.npz
```

Each run writes prediction probabilities and labels before aggregate metrics are calculated.
Classification thresholds are selected on the validation period and frozen for test evaluation.

## 7. Software checks

```bash
pytest
python scripts/train.py --config configs/smoke.yaml
```

The included `results/smoke` directory comes from a small synthetic dataset. It is a software check,
not a scientific result for IEEE-CIS, YelpChi, or Amazon.

## 8. Documentation

- `docs/DATASET_MANIFEST.md` lists source routes and expected files.
- `docs/MODEL_SPECIFICATION.md` records equations and the main parameter values.
- `docs/EXPERIMENT_PROTOCOL.md` explains split, masking, and evaluation rules.
- `docs/RESULTS_GUIDE.md` describes generated files and experiment families.
- `docs/DATA_AVAILABILITY.md` provides a data availability statement.
- `docs/SMOKE_RESULTS.md` records the synthetic smoke run.
