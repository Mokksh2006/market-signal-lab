# Phase 3: Sequence models and systems benchmarks

## Research question

Does a 30-session sequence provide predictive information beyond the same ten current-session features? What computational cost comes with that change?

The benchmark compares a historical up-rate, logistic regression, a feedforward MLP, a one-layer LSTM and a one-layer GRU. Both recurrent networks have hidden size 16. The training objective is binary cross-entropy on the next-session direction; AdamW, batch size 64, learning rate 0.001, and validation-based early stopping (patience 10) are shared by all three neural models.

## Fair evaluation

- Reuse the same expanding-window folds from `walk_forward.py`: 1,260 initial training rows, 252 validation rows, 252 test rows, and one-session label purges at boundaries.
- Each sequence includes the current feature row and the previous 29 usable feature rows. Validation and test sequences may use prior historical context, including rows whose labels were purged. No sequence includes a feature dated after its prediction endpoint.
- Fit the standardizer to training feature rows only. The first 29 training rows provide context, and their labels are excluded for **every** model. The MLP and logistic regression are retrained on the same supervised endpoints. Their results may therefore differ slightly from Phase 2. Validation and test dates are unchanged when the source data are identical.
- Neural networks restart for every fold. No test labels affect fitting or early stopping.
- The 2022–2025 period has already been inspected. Treat these comparisons as development experiments; 2026 remains reserved for the final evaluation. All inputs and target dates are before 2026-01-01. Incomplete final test blocks are omitted.

## Run

From the existing project directory, with the virtual environment activated:

```powershell
python -m pytest -q
python sequence_models.py --synthetic --epochs 2 --out runs/sequence_smoke
python sequence_models.py --ticker SPY --epochs 100 --out runs/sequence_SPY
foreach ($ticker in @('QQQ','AAPL','NVDA')) {
    python sequence_models.py --ticker $ticker --epochs 100 --out "runs/sequence_$ticker"
}
```

Downloads are retried up to three times. Successful downloads are cached as OHLCV CSVs under `data/cache/` (already gitignored). The cache is reused for subsequent runs with the same ticker/date range. Use `--refresh` to explicitly replace it, or `--csv path/to/prices.csv` for an offline dataset with Date, Open, High, Low, Close, Volume columns and consistently adjusted prices. Never use synthetic results as market evidence.

## Outputs

- `metrics.json`: pooled metrics, mean fold metrics, fold date spans, hardware details and mean benchmark measurements
- `fold_metrics.csv`: every model's accuracy, balanced accuracy, ROC-AUC, log loss and Brier score for each fold
- `benchmark.csv`: parameters, epochs, training time, seconds/epoch, median and p95 forward latency, throughput for batch sizes 1 and 64 (or the smaller test size)
- `predictions.csv`: timestamp-aligned probabilities, labels and next-session returns
- `training.csv`: training and validation loss curves
- `fold_auc.png`: chronological ROC-AUC comparison

## Timing caveats

The MLP has 897 parameters, LSTM 1,809 and GRU 1,361. These counts follow from the chosen architectures, not measured predictive success. Inference uses eval/inference mode, five warm-up passes and 30 timed forwards per batch size. CUDA calls are synchronized. Inputs are already on the selected device; latency excludes I/O, preprocessing, transfers and probability conversion. Training time includes optimization, validation, early stopping and checkpoint restoration, excluding data preparation and model/optimizer initialization. Mean benchmark values are averages of per-fold summaries, not quantiles pooled over all trials. Report hardware and thread settings with results. Early stopping makes total training time dependent on epochs; also compare seconds/epoch.

To check CUDA availability:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Only if True, run a matching CPU/CUDA experiment with the same cached dataset and configuration:

```powershell
python sequence_models.py --ticker SPY --epochs 100 --device cuda --out runs/sequence_SPY_cuda
```

CUDA is optional; no GPU performance claim can be made without an actual GPU run. A small recurrent model can be slower on a GPU for single-sample inference due to overhead. Timing on one CPU thread is a controlled baseline, not maximum achievable CPU throughput. The LSTM/GRU comparison also changes model capacity and historical input context, so it does not isolate architecture alone. A future flattened-window MLP ablation can separate those effects.

## Status

Ten automated tests and the synthetic CLI smoke test passed locally on CPU. Real-market performance and GPU timing are pending. The original project files are unchanged. This is an AI-assisted implementation; review the code, reproduce the experiments and understand the methodology before presenting it as your own research.
