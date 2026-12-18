# Reproduction check on a CUDA GPU

The paper's results were produced on an Apple M4 Pro (PyTorch MPS backend), seed 0. Before release, the pipeline was rerun from this repository on a different machine (NVIDIA RTX 5060 Ti, CUDA, PyTorch 2.11, LightGBM 4.7, XGBoost 3.4, scikit-learn 1.9) with the official Kaggle IEEE-CIS files and the CARE-GNN copies of YelpChi and Amazon. All values are test-set AUPRC.

## Deterministic models: reproduced exactly

| Model | Setting | Paper | Rerun |
|---|---|---:|---:|
| LightGBM | IEEE-CIS, 100% | 0.4974 | 0.4974 |
| LightGBM | IEEE-CIS, 1% / 5% / 10% / 20% | 0.3385 / 0.4161 / 0.4472 / 0.4604 | 0.3385 / 0.4161 / 0.4472 / 0.4604 |
| HistGBDT | YelpChi / Amazon, 10% | 0.6308 / 0.8798 | 0.6308 / 0.8798 |
| GBDT + first-order graph statistics | Amazon, 10% | 0.8996 | 0.8996 |

The data split is identical: 11,988 / 4,611 / 4,064 frauds in the training, validation and test periods.

## Models that depend on the hardware or library version

| Model | Setting | Paper (MPS) | Rerun (CUDA) |
|---|---|---:|---:|
| XGBoost | IEEE-CIS, 1% / 5% / 10% / 20% | 0.3400 / 0.4138 / 0.4304 / 0.4507 | 0.3398 / 0.4097 / 0.4357 / 0.4495 |
| HGT | IEEE-CIS, 1% / 5% / 10% / 20% | 0.2676 / 0.3297 / 0.3778 / 0.3600 | 0.2664 / 0.3386 / 0.3589 / 0.3721 |
| TGN | IEEE-CIS, 1% / 5% / 10% / 20% | 0.2989 / 0.3586 / 0.3584 / 0.3360 | 0.2991 / 0.3525 / 0.3573 / 0.3649 |
| LightGBM + HGT | IEEE-CIS, 1% / 5% / 10% / 20% | 0.3572 / 0.4178 / 0.4544 / 0.4640 | 0.3583 / 0.4225 / 0.4523 / 0.4652 |
| LightGBM + TGN | IEEE-CIS, 1% / 5% / 10% / 20% | 0.3708 / 0.4259 / 0.4536 / 0.4622 | 0.3722 / 0.4233 / 0.4504 / 0.4634 |
| DEHGAT-Graph / DEHGAT | IEEE-CIS, 100% | 0.4056 / 0.5009 | 0.394 / 0.500 |

Graph models trained with different floating-point kernels follow different optimization paths, so single graph models at low label ratios can move by a few hundredths of AUPRC. After validation-tuned fusion with LightGBM the differences shrink to about 0.005.

## Rows produced by this release

The 12-12 experiment folders held the Logistic Regression, MLP and Random Forest results on YelpChi and Amazon, and the YelpChi value of the GBDT + first-order graph statistics, but not the exact settings behind them. `scripts/run_static_tabular_baselines.py` fixes those settings, and the paper reports the values it prints:

| Model | YelpChi AUPRC / AUROC / Fraud F1 | Amazon AUPRC / AUROC / Fraud F1 |
|---|---|---|
| LR | 0.3538 / 0.7512 / 0.4103 | 0.8636 / 0.9677 / 0.8014 |
| MLP | 0.3588 / 0.7288 / 0.3749 | 0.8119 / 0.9410 / 0.7299 |
| RF | 0.5975 / 0.8596 / 0.5572 | 0.8403 / 0.9616 / 0.7227 |
| GBDT + first-order graph statistics | 0.7306 / 0.9213 / 0.6657 | 0.8996 / 0.9606 / 0.8333 |
