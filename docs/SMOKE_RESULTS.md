# Synthetic software-check results

These outputs were generated from the compact synthetic configuration in `configs/smoke.yaml`. They check data flow, graph sampling, training, metrics, baseline interfaces, rolling-window evaluation, latency measurement, and plotting. They are not findings for IEEE-CIS, YelpChi, or Amazon Fraud.

## DEHGAT test metrics

| Metric | Value |
|---|---:|
| AUPRC | 0.1955 |
| AUROC | 0.6370 |
| Macro-F1 | 0.6087 |
| Fraud precision | 0.5000 |
| Fraud recall | 0.1667 |
| Fraud F1 | 0.2500 |
| Brier score | 0.2069 |
| ECE | 0.3868 |

## Tabular interface checks

| Model | AUPRC | AUROC | Fraud F1 |
|---|---:|---:|---:|
| logistic_regression | 0.6826 | 0.9815 | 0.7692 |
| random_forest | 0.7885 | 0.9833 | 0.4444 |
| xgboost | 0.7931 | 0.9704 | 0.7273 |
| lightgbm | 0.8302 | 0.9852 | 0.6667 |

The synthetic generator creates simple attribute signals, so tabular models can be stronger than the graph model in this small check. This comparison is not intended to establish model rankings.

## Efficiency check

| Item | Value |
|---|---:|
| Parameters | 28,133 |
| Mean sampled nodes | 5.00 |
| Mean sampled edges | 8.00 |
| Sampling mean | 0.154 ms |
| Inference mean | 2.279 ms |
| End-to-end p50 | 1.886 ms |
| End-to-end p95 | 5.438 ms |
| End-to-end p99 | 6.071 ms |
| Throughput | 410.25 transactions/s |

## Generated figures

- receiver operating characteristic curve;
- precision-recall curve;
- reliability curve;
- rolling-window AUPRC curve.
