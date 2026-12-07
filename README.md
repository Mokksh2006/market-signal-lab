# Market Signal Lab

An experimental benchmark for predicting next-session equity direction using historical OHLCV data, logistic regression, and PyTorch. The research question is whether a small nonlinear model improves on simple baselines when evaluated strictly out of sample.

## Quick start

Python 3.11 recommended. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe market_signal.py --ticker SPY --out runs/spy
```

On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python` in the commands above.

The default interval is 2010-01-01 through 2025-12-31 (end exclusive). Data is downloaded via yfinance with adjusted OHLC prices. Availability and revisions depend on the provider. To use your own data, pass `--csv data/prices.csv` with columns `Date,Open,High,Low,Close,Volume` and consistent price adjustments. Retain source and retrieval date for reproducibility. The CSV is filtered by the requested dates. No market data is redistributed in this repo.

Offline smoke test (fictional data, **not financial evidence**):

```bash
python market_signal.py --synthetic --epochs 30 --out runs/smoke
```

## Method

```mermaid
flowchart LR
    A[Daily OHLCV] --> B[Causal feature engineering]
    B --> C[Chronological split]
    C --> D[Train-only scaling]
    D --> E[Baseline and logistic regression]
    D --> F[PyTorch MLP]
    F --> G[Validation early stopping]
    E --> H[Held-out test metrics]
    G --> H
```

At the end of session t, the model estimates the probability that the next session's adjusted close exceeds the current adjusted close. The target is `1` if `Close[t+1] / Close[t] - 1 > 0`, otherwise `0`. Ten features encode trailing returns, rolling volatility, moving-average gaps, daily range, intraday return, and relative volume. Features use information up to session t only.

- **Data:** chronological 60% training, 20% validation, 20% test. Labels crossing split boundaries are excluded. Scaling uses training observations only.
- **Baselines:** constant probability equal to the training up-day frequency, and logistic regression with fixed default regularization.
- **Neural network:** 10 inputs, hidden layers of 32 and 16 units, ReLU, dropout, and a single output logit. AdamW minimizes binary cross entropy; validation loss selects the checkpoint, with early stopping.
- **Evaluation:** accuracy, balanced accuracy, ROC-AUC, log loss, and Brier score. The fixed threshold is 0.5. Lower log loss/Brier is better; ROC-AUC near 0.5 indicates weak discrimination. Compare both baselines before attributing value to the MLP.

## Outputs

Each run writes `metrics.json` (source, configuration, date ranges, scores), `predictions.csv` (feature dates, target dates, probabilities, labels), `training.csv`, `learning_curves.png`, and `model.pt` (weights and scaling parameters). Outputs are ignored by Git by default; commit a concise result summary after running on real data. Model checkpoints should be loaded only from trusted sources.

## Verification and current status

Four automated tests cover feature causality, correct next-session labels, purged split boundaries, and a neural-network training smoke test. GitHub Actions runs the tests and an offline end-to-end benchmark on pushes and pull requests.

The initial offline run passed all tests. See `examples/synthetic_metrics.json` for its explicitly synthetic results. Those results do not demonstrate market predictability. Real-data results are pending an internet-enabled run; do not infer profitability or claim performance based on the synthetic run.

## Limitations

Daily adjusted data may be revised and is not a point-in-time institutional dataset. The experiment uses one ticker by default, a single held-out period, and no transaction costs or executable trading simulation. A signal computed at the close cannot be assumed to execute at that same close. No investment or trading conclusions follow from this experiment. Once test results have been inspected, future model selection should use earlier data and reserve a fresh untouched evaluation period.

## Next experiments

1. Run SPY and report all baseline comparisons, including negative results.
2. Implement expanding-window validation and compare performance across market regimes. Decide model settings from validation windows only.
3. Compare an ordered sequence model (e.g. GRU) with the MLP using identical targets and evaluation periods.
4. Benchmark CPU versus GPU batch throughput if hardware is available; on this small dataset GPU overhead may dominate.
5. Add uncertainty estimates with a time-series block bootstrap and document data-source/version details.

This is a research and learning project, not a trading system.
