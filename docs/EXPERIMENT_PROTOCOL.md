# Experiment protocol

## Historical visibility

A target transaction is scored before its node and proxy edges update the persistent graph state. Every sampled historical transaction satisfies `historical_time < target_time` and falls inside the configured window. Proxy counts, amount summaries, and time gaps are computed only from earlier transactions.

Transactions with equal `TransactionDT` are ordered by `TransactionID`. This stable order is used consistently by preprocessing, sampling, prediction files, and rolling-window analysis.

## Label visibility

Only the training period is eligible for artificial label hiding. The hidden labels remain available to the final analysis code but are not read by the model, the pseudo-label filter, early stopping, threshold selection, or class-weight calculation.

Each class is sampled separately at the requested visible-label rate. All models compared under one seed should use the same saved mask.

## Model selection

- Training period: gradient updates and graph history.
- Validation period: early stopping, hyperparameters, threshold, and optional calibration.
- Test period: one frozen evaluation.

## Main metrics

AUPRC is the primary metric. AUROC, macro-F1, fraud precision, fraud recall, fraud F1, Recall@FPR=1%, Brier score, and expected calibration error are secondary metrics.

## Repeated runs

Use the ten seeds listed in the YAML files. Aggregate mean and standard deviation. Pair model results by seed before applying a Wilcoxon signed-rank test, and use Holm correction when several baselines are compared.

## Efficiency

Report feature preparation, graph update and sampling, neural inference, end-to-end p50/p95/p99, peak memory, parameter count, and throughput. The measurement command includes warm-up iterations and saves every timed run.
