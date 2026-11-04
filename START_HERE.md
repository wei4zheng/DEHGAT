# Start here

## 1. Install the environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Download public datasets

```bash
python scripts/download_datasets.py --public
```

This command tries the public IEEE-CIS processed table, YelpChi, and Amazon Fraud. Source failures are written to `data/raw/download_manifest.json`.

The original IEEE-CIS competition files require Kaggle access:

```bash
pip install kaggle
python scripts/download_datasets.py --ieee-cis
```

## 3. Prepare IEEE-CIS

Original competition files:

```bash
python scripts/prepare_ieee_cis.py --config configs/ieee_cis.yaml
```

Public processed table:

```bash
python scripts/prepare_ieee_cis.py --config configs/ieee_cis_hf.yaml
```

## 4. Train the model

```bash
python scripts/train.py --config configs/ieee_cis.yaml --label-rate 0.10 --seed 0
```

## 5. Run the experiment families

```bash
python scripts/run_baselines.py --config configs/ieee_cis.yaml
python scripts/run_label_rates.py --config configs/ieee_cis.yaml
python scripts/run_ablation.py --config configs/ieee_cis.yaml
python scripts/benchmark_efficiency.py --config configs/ieee_cis.yaml
```

## 6. Check the installation without external data

```bash
pytest
python scripts/train.py --config configs/smoke.yaml
```

The bundled smoke outputs use synthetic data and are not scientific dataset results.
