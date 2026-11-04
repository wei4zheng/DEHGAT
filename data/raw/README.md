# Raw dataset directory

The repository keeps raw datasets outside version control. Use the downloader from the repository root:

```bash
python scripts/download_datasets.py --public
```

Original IEEE-CIS competition files require Kaggle authorization:

```bash
python scripts/download_datasets.py --ieee-cis
```

Expected paths:

```text
data/raw/ieee_cis/train_transaction.csv
data/raw/ieee_cis/train_identity.csv
data/raw/ieee_cis_hf/fraud_features.parquet
data/raw/yelpchi/YelpChi.mat
data/raw/amazon/Amazon.mat
```

`download_manifest.json` is created after download attempts and records source URLs, sizes, checksums, and errors.
