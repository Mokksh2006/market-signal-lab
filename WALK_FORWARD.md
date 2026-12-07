# Experiment 2: expanding-window evaluation

## Motivation

The first experiment used a single chronological 60/20/20 partition. Its four assets showed little evidence of next-session directional predictability. This experiment asks whether performance is stable across market periods when models are retrained periodically.

## Protocol

- Data: daily adjusted OHLCV from Yahoo Finance via yfinance (2010 through 2025 by default).
- Features and target: unchanged from `market_signal.py`. At session t's close, predict whether session t+1's close-to-close return is positive.
- Start with 1,260 usable feature rows (approximately five trading years), followed by 252 validation rows and 252 test rows. Expand the training window by 252 rows after each fold. Only full test blocks are evaluated; any unused trailing rows are reported.
- Purge training and validation labels whose target dates reach the next partition. Refit the feature scaler, logistic regression and MLP in each fold. Use validation loss for MLP early stopping; test predictions never select epochs.
- Compare against the fold's training up-rate, with a 0.5 classification threshold. Report per-fold and pooled accuracy, balanced accuracy, ROC-AUC, log loss and Brier score. Pooled AUC compares probabilities across folds; mean fold AUC compares ranking within folds.
- All historical folds are exploratory because some historical results have already been examined. The program rejects end dates beyond 2026-01-01 to protect a future holdout. Freeze model/feature choices before a separate evaluation on 2026 data.
- No transaction costs, tradable execution assumption, profitability estimate or significance claim is included. Assets and adjacent daily observations are not independent.

## Commands (PowerShell)

```powershell
python -m pytest -q
python walk_forward.py --synthetic --epochs 2 --out runs/walk_smoke
foreach ($ticker in @('SPY','QQQ','AAPL','NVDA')) {
    python walk_forward.py --ticker $ticker --epochs 100 --out "runs/walk_$ticker"
}
```

Inspect `metrics.json`, `fold_metrics.csv`, `predictions.csv`, `training.csv` and `fold_auc.png` in each output folder. The output folders are ignored by Git intentionally. Commit summaries after checking them, not raw price datasets or trained artifacts.

## Initial experiment (user-run historical results)

Single chronological holdout: 801 test observations per asset, feature dates 2022-10-20 through 2025-12-30; random seed 42.

| Asset | Baseline accuracy | Logistic AUC | MLP accuracy | MLP AUC |
|---|---:|---:|---:|---:|
| SPY | 56.43% | 0.5046 | 56.43% | 0.4725 |
| QQQ | 56.68% | 0.5076 | 56.80% | 0.5019 |
| AAPL | 54.18% | 0.4787 | 51.94% | 0.4788 |
| NVDA | 54.93% | 0.5063 | 53.56% | 0.5150 |

The first experiment did not show robust predictive advantage. These are descriptive results from a single seed and split, not evidence of profitability. The walk-forward experiment tests stability across historical windows; it is not a new untouched holdout.

## Status of this update

The original four unit tests and two new tests passed locally; the synthetic CLI smoke run also completed. No actual market walk-forward results are claimed yet.
