# Reproduction notes

## Results of the revised paper (seeds 0-4)

All accuracy results of the revised paper (Tables 5-10, 12 and 13, Figures 5 and 6, and Appendix Table A.2) were produced from this repository on one NVIDIA RTX 5060 Ti (PyTorch with CUDA, LightGBM 4.7, XGBoost 3.4, scikit-learn 1.9) with the official Kaggle IEEE-CIS files and the DGL copies of YelpChi and Amazon, following step 5 of the README. The latency measurements of Table 11 were made on an Apple M4 Pro.

The aggregated results behind every table and figure are in `results/`:

| File | Contents |
|---|---|
| `results/ieee_multiseed/summary.json`, `summary.md` | IEEE-CIS: per-seed and mean metrics of every system at 1%, 5%, 10%, 20% and 100% visible training labels; paired stratified bootstrap (B = 1,000) of every comparison; fixed-weight and 1,000-label fusion; ablations at 1%, 10% and 100% |
| `results/ieee_multiseed/paper_tables.json`, `paper_tables.md` | IEEE-CIS: out-of-time segments S1-S4, confusion matrices of seed 0, EMA teacher and student AUPRC, pseudo-label statistics |
| `results/static/` | YelpChi and Amazon, 10% visible training labels: training records of DEHGAT-Graph, tabular and graph baselines, and the fusion results of seeds 0-4 |

`python scripts/eval_ieee_multiseed.py` and `python scripts/eval_ieee_paper_tables.py` rebuild the IEEE-CIS files from the per-seed scores, and `python scripts/eval_static_gbdt_dehgat_fusion.py --seeds 0 1 2 3 4` rebuilds the static fusion files. Per-transaction scores, candidate caches and checkpoints are not included because they are derived from the Kaggle and DGL data; the scripts regenerate them.

Tree models are deterministic and reproduce exactly. Graph models can differ slightly across devices and library versions because of floating-point accumulation order.

## Earlier single-seed check (commit 6b0847e)

The first release of this repository was checked against the single-seed (seed 0) results of the earlier manuscript, which were produced on an Apple M4 Pro (PyTorch MPS). Rerun on the RTX 5060 Ti:

- LightGBM on IEEE-CIS (0.4974 at 100%; 0.3385 / 0.4161 / 0.4472 / 0.4604 at 1% / 5% / 10% / 20%), HistGBDT on YelpChi and Amazon (0.6308 / 0.8798) and the GBDT with first-order graph statistics on Amazon (0.8996) reproduced exactly, with the same split (11,988 / 4,611 / 4,064 frauds in the training, validation and test periods).
- Low-label HGT and TGN moved by up to 0.03 AUPRC between MPS and CUDA, and by about 0.005 after fusion with LightGBM.
- DEHGAT-Graph on IEEE-CIS at 1% labels reproduced its MPS value (0.2776).

The revised paper no longer uses these single-seed values; all of its accuracy results come from the five-seed runs above.
