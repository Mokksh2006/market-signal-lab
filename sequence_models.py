"""Leakage-aware walk-forward benchmark of MLP, LSTM and GRU classifiers."""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from market_signal import FEATURES, MLP, load_prices, make_features, score
from walk_forward import expanding_splits, span

MODELS = ('train_up_rate', 'logistic_regression', 'pytorch_mlp', 'pytorch_lstm', 'pytorch_gru')
NEURAL = MODELS[2:]


class RecurrentClassifier(nn.Module):
    def __init__(self, n_features, kind, hidden=16):
        super().__init__()
        if kind not in ('lstm', 'gru'):
            raise ValueError('Unknown recurrent architecture')
        cls = nn.LSTM if kind == 'lstm' else nn.GRU
        self.rnn = cls(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :]).squeeze(-1)


def build_windows(features, endpoints, scaler, lookback):
    """Use feature rows up to and including each endpoint, never a future row.

    Historical context may cross a split boundary; only endpoint labels are
    used for fitting/scoring, and the scaler is fitted on training rows only.
    """
    if lookback < 1 or not features.index.is_unique or not features.index.is_monotonic_increasing:
        raise ValueError('Need positive lookback and sorted unique dates')
    pos = features.index.get_indexer(endpoints.index)
    if (pos < lookback - 1).any():
        raise ValueError('Missing endpoint or insufficient historical context')
    arr = scaler.transform(features[FEATURES]).astype(np.float32)
    indices = pos[:, None] - np.arange(lookback - 1, -1, -1)
    return np.ascontiguousarray(arr[indices])


def fold_inputs(features, train, val, test, lookback):
    # The first lookback-1 rows are context only. Every model uses identical
    # supervised endpoints; all validation/test endpoints remain unchanged.
    aligned_train = train.iloc[lookback - 1:]
    if len(aligned_train) < 2 or any(s.target.nunique() < 2 for s in (aligned_train, val, test)):
        raise ValueError('Insufficient training endpoints or missing target class')
    scaler = StandardScaler().fit(train[FEATURES])
    parts = (aligned_train, val, test)
    windows = [build_windows(features, s, scaler, lookback) for s in parts]
    labels = [s.target.to_numpy(dtype=np.int64) for s in parts]
    return windows, labels, aligned_train


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def fit_network(model_name, x, y, xv, yv, seed, epochs, device):
    torch.manual_seed(seed)
    if model_name == 'pytorch_mlp':
        model = MLP(x.shape[-1])
    else:
        model = RecurrentClassifier(x.shape[-1], model_name.removeprefix('pytorch_'))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.as_tensor(x, dtype=torch.float32),
                                     torch.tensor(y, dtype=torch.float32)),
                        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    xv = torch.as_tensor(xv, dtype=torch.float32, device=device)
    yv = torch.as_tensor(yv, dtype=torch.float32, device=device)
    best, best_state, stale, history = float('inf'), None, 0, []
    sync(device)
    begin = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total = 0.
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(xv), yv).item()
        if not np.isfinite(vl):
            raise ValueError('Non-finite validation loss')
        history.append({'epoch': epoch + 1, 'train_loss': total / len(x), 'val_loss': vl})
        if vl < best - 1e-5:
            best, stale = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break
    model.load_state_dict(best_state)
    sync(device)
    return model, history, time.perf_counter() - begin


def benchmark(model, x, device, repeats=30):
    """Measure model-forward latency on preloaded tensors, excluding transfer.

    One sample and a batch of up to 64; warm up each shape before timing.
    """
    model.eval()
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    result = {}
    with torch.inference_mode():
        p = model(xt).sigmoid().cpu().numpy()
        for size in (1, min(64, len(xt))):
            batch = xt[:size]
            for _ in range(5):
                model(batch)
            sync(device)
            elapsed = []
            for _ in range(repeats):
                start = time.perf_counter()
                model(batch)
                sync(device)
                elapsed.append(time.perf_counter() - start)
            median = float(np.median(elapsed))
            result[f'batch_{size}_median_ms'] = median * 1000
            result[f'batch_{size}_p95_ms'] = float(np.percentile(elapsed, 95)) * 1000
            result[f'batch_{size}_samples_per_second'] = size / median
    return p, result


def evaluate_fold(features, train, val, test, lookback, seed, epochs, device, repeats=30):
    (x, xv, xt), (y, yv, yt), aligned = fold_inputs(features, train, val, test, lookback)
    pred = test[['target_date', 'target', 'next_return']].copy()
    pred['train_up_rate'] = y.mean()
    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(x[:, -1], y)
    pred['logistic_regression'] = lr.predict_proba(xt[:, -1])[:, 1]
    histories, perf = [], []
    for name in NEURAL:
        inputs = (x[:, -1], xv[:, -1], xt[:, -1]) if name == 'pytorch_mlp' else (x, xv, xt)
        model, history, seconds = fit_network(name, inputs[0], y, inputs[1], yv, seed, epochs, device)
        p, timings = benchmark(model, inputs[2], device, repeats)
        pred[name] = p
        histories.extend(dict(model=name, **row) for row in history)
        perf.append(dict(model=name, parameters=sum(p.numel() for p in model.parameters()),
                         epochs_run=len(history), training_seconds=seconds,
                         seconds_per_epoch=seconds / len(history), **timings))
    return pred, histories, perf, aligned


def get_prices(args):
    if args.synthetic or args.csv:
        return load_prices(args.ticker, args.start, args.end, args.csv, args.synthetic, args.seed), ('SYNTHETIC (not market data)' if args.synthetic else 'CSV')
    # A local copy permits offline reruns and consistent input across CPU/GPU.
    cache = Path(args.cache_dir) / f'{args.ticker.upper()}_{args.start}_{args.end}.csv'
    if cache.exists() and not args.refresh:
        return load_prices(args.ticker, args.start, args.end, str(cache)), 'Yahoo Finance (cached CSV)'
    for attempt in range(3):
        try:
            df = load_prices(args.ticker, args.start, args.end)
            if df.empty:
                raise ValueError('Empty data')
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index_label='Date')
            return df, 'Yahoo Finance via yfinance'
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError('Market download failed after 3 attempts. Retry later or use --csv.') from exc
            print(f'Download attempt {attempt + 1} failed; retrying.', flush=True)
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ticker', default='SPY')
    parser.add_argument('--start', default='2010-01-01')
    parser.add_argument('--end', default='2026-01-01')
    src = parser.add_mutually_exclusive_group()
    src.add_argument('--csv')
    src.add_argument('--synthetic', action='store_true')
    parser.add_argument('--initial-train', type=int, default=1260)
    parser.add_argument('--val-size', type=int, default=252)
    parser.add_argument('--test-size', type=int, default=252)
    parser.add_argument('--lookback', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--cache-dir', default='data/cache')
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--out', default='runs/sequence_spy')
    args = parser.parse_args()
    if min(args.epochs, args.lookback, args.threads, args.repeats) < 1 or args.initial_train <= args.lookback + 1 or min(args.val_size, args.test_size) < 2:
        parser.error('Positive counts required; initial training window must exceed lookback by at least two rows')
    if pd.Timestamp(args.end) > pd.Timestamp('2026-01-01'):
        parser.error('2026 data reserved for final holdout')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    prices, source = get_prices(args)
    f = make_features(prices)
    f = f.loc[f.target_date < pd.Timestamp(args.end)]
    predictions, histories, timings, metric_rows, folds = [], [], [], [], []
    for i, (train, val, test) in enumerate(expanding_splits(f, args.initial_train, args.val_size, args.test_size), 1):
        pred, history, perf, aligned = evaluate_fold(f, train, val, test, args.lookback, args.seed, args.epochs, args.device, args.repeats)
        pred['fold'] = i
        predictions.append(pred)
        histories.extend(dict(fold=i, **r) for r in history)
        timings.extend(dict(fold=i, **r) for r in perf)
        folds.append(dict(fold=i, train=span(aligned), validation=span(val), test=span(test)))
        aucs = []
        for name in MODELS:
            m = score(pred.target.to_numpy(), pred[name].to_numpy())
            metric_rows.append(dict(fold=i, model=name, **m))
            if name in NEURAL:
                aucs.append(f'{name}: {m["roc_auc"]:.4f}')
        print(f'Fold {i}: {test.index[0].date()} to {test.index[-1].date()} | ' + ' | '.join(aucs), flush=True)
    all_pred = pd.concat(predictions)
    assert all_pred.index.is_unique
    metrics = pd.DataFrame(metric_rows)
    perf = pd.DataFrame(timings)
    summary = dict(source=source, config=vars(args), features=FEATURES, fold_count=len(folds), test_observations=len(all_pred),
                   test_span=span(all_pred), unused_trailing_rows=int((f.index > all_pred.index[-1]).sum()),
                   environment=dict(platform=platform.platform(), processor=platform.processor(), torch=str(torch.__version__), threads=args.threads,
                                    gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None),
                   pooled_metrics={name: score(all_pred.target.to_numpy(), all_pred[name].to_numpy()) for name in MODELS},
                   mean_fold_metrics=metrics.groupby('model').mean(numeric_only=True).drop(columns='fold').to_dict(orient='index'),
                   mean_benchmark=perf.groupby('model').mean(numeric_only=True).drop(columns='fold').to_dict(orient='index'), folds=folds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    all_pred.to_csv(out / 'predictions.csv', index_label='feature_date')
    metrics.to_csv(out / 'fold_metrics.csv', index=False)
    perf.to_csv(out / 'benchmark.csv', index=False)
    pd.DataFrame(histories).to_csv(out / 'training.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, group in metrics.groupby('model'):
        ax.plot(group.fold, group.roc_auc, marker='o', label=name)
    ax.axhline(.5, color='gray', linestyle='--', linewidth=1)
    ax.set(xlabel='Test fold', ylabel='ROC-AUC', title=f'{args.ticker}: sequence benchmark' + (' (synthetic)' if args.synthetic else ''))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'fold_auc.png', dpi=150)
    plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k != 'folds'}, indent=2))


if __name__ == '__main__':
    main()
