# Dataset manifest

## IEEE-CIS Fraud Detection

### Original competition files

- Access: Kaggle competition `ieee-fraud-detection`
- Local files: `data/raw/ieee_cis/train_transaction.csv` and `train_identity.csv`
- Intended use: the main chronological transaction experiment with the original fields
- Access condition: a Kaggle account, accepted competition rules, and an API token

Command:

```bash
python scripts/download_datasets.py --ieee-cis
```

### Public processed table

- Repository: `Kshitijbhatt1998/ieee-fraud-detection-pipeline-features`
- Local file: `data/raw/ieee_cis_hf/fraud_features.parquet`
- Expected SHA256: `e97ec2bbdefee767b671fa918c411f999449449c154c363efba65a30a4fb6ec0`
- Intended use: public code execution when the competition files are unavailable

The public table contains derived calendar and aggregate fields. The configuration removes calendar fields and any historical label-rate or aggregate fields that could violate the historical-visibility protocol. This source is not interchangeable with the original 394-field competition table, and results should identify the source explicitly.

Command:

```bash
python scripts/download_datasets.py --ieee-cis-hf
python scripts/prepare_ieee_cis.py --config configs/ieee_cis_hf.yaml
```

## YelpChi

- Local file: `data/raw/yelpchi/YelpChi.mat`
- Expected nodes: 45,954
- Expected feature dimension: 32
- Relations: `net_rur`, `net_rsr`, and `net_rtr`
- Download sources: SplitGNN, CARE-GNN, and the DGL data mirror

## Amazon Fraud

- Local file: `data/raw/amazon/Amazon.mat`
- Expected nodes: 11,944
- Expected feature dimension: 25
- Relations: `net_upu`, `net_usu`, and `net_uvu`
- Download sources: SplitGNN, CARE-GNN, and the DGL data mirror

## Public download command

```bash
python scripts/download_datasets.py --public
```

The command writes local paths, file sizes, checksums, source URLs, and failures to `data/raw/download_manifest.json`.
