# Results guide

## Scientific result files

Each training run writes:

- `validation_predictions.npz` and `test_predictions.npz` with labels, probabilities, identifiers, and the frozen threshold;
- `validation_metrics.json` and `test_metrics.json` with AUPRC, AUROC, macro-F1, fraud-class metrics, Recall@FPR=1%, Brier score, and ECE;
- `training_history.json` with supervised, node-consistency, and subgraph losses;
- `environment.json` with package, hardware, and runtime details;
- the best exponential-moving-average teacher checkpoint.

## Experiment families

- `run_label_rates.py` evaluates 1%, 5%, 10%, 20%, and 100% visible training labels.
- `run_ablation.py` disables relations, edge attributes, time encoding, graph updates, and semi-supervised losses.
- `run_rolling_windows.py` evaluates consecutive out-of-time windows.
- `benchmark_efficiency.py` records parameter count, peak memory, model time, end-to-end latency, and throughput.
- `run_baselines.py` trains tabular and graph baselines under the same split and feature access.

## Synthetic smoke outputs

The repository includes a small synthetic run under `results/smoke`. These files confirm that the software path executes and that plotting commands receive valid inputs. They are not dataset findings and should not be reported as IEEE-CIS, YelpChi, or Amazon results.
