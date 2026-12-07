"""Chronological benchmark of next-session equity direction prediction."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FEATURES = ['ret_1', 'ret_5', 'ret_20', 'vol_5', 'vol_20', 'ma_gap_5',
            'ma_gap_20', 'intraday_range', 'intraday_ret', 'volume_z20']


def load_prices(ticker, start, end, csv=None, synthetic=False, seed=42):
    if synthetic:
        # Deliberately fictional, for pipeline testing only.
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range('2010-01-01', periods=2200)
        r = rng.normal(0.0002, 0.012, len(dates))
        close = 100 * np.exp(np.cumsum(r))
        op = close * np.exp(rng.normal(0, .004, len(dates)))
        df = pd.DataFrame({'Open': op, 'High': np.maximum(op, close)*1.006,
                           'Low': np.minimum(op, close)*.994, 'Close': close,
                           'Volume': rng.integers(100000, 2000000, len(dates))}, index=dates)
    elif csv:
        df = pd.read_csv(csv, parse_dates=['Date']).set_index('Date')
    else:
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df = df.droplevel(1, axis=1)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    df = df.sort_index()[cols].astype(float)
    if df.empty or df.index.has_duplicates:
        raise ValueError('Price data is empty or has duplicate dates.')
    if not np.isfinite(df.to_numpy()).all() or (df[cols[:4]] <= 0).any().any() or (df.Volume < 0).any():
        raise ValueError('Invalid OHLCV values; clean source data first.')
    if not synthetic:
        df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))]
    return df


def make_features(df):
    """Features available after session t closes; label uses session t+1."""
    c, v = df.Close, df.Volume
    ret = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for n in (1, 5, 20):
        f[f'ret_{n}'] = c.pct_change(n)
    for n in (5, 20):
        f[f'vol_{n}'] = ret.rolling(n).std()
        f[f'ma_gap_{n}'] = c / c.rolling(n).mean() - 1
    f['intraday_range'] = (df.High - df.Low) / c
    f['intraday_ret'] = c / df.Open - 1
    f['volume_z20'] = (v - v.rolling(20).mean()) / v.rolling(20).std().replace(0, np.nan)
    f['next_return'] = c.shift(-1) / c - 1
    f['target_date'] = df.index.to_series().shift(-1)
    f = f.replace([np.inf, -np.inf], np.nan).dropna()
    f['target'] = (f.next_return > 0).astype(int)
    return f


def chronological_split(f):
    """60/20/20 chronological partitions; purge labels crossing boundaries."""
    if len(f) < 250:
        raise ValueError('Need at least 250 usable observations.')
    a, b = int(.6*len(f)), int(.8*len(f))
    train, val, test = f.iloc[:a], f.iloc[a:b], f.iloc[b:]
    train = train[train.target_date < val.index[0]]
    val = val[val.target_date < test.index[0]]
    return train, val, test


class MLP(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Dropout(.1),
                                 nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(x, y, xv, yv, seed, epochs, device):
    torch.manual_seed(seed)
    model = MLP(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32),
                                     torch.tensor(y, dtype=torch.float32)),
                        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    xv = torch.tensor(xv, dtype=torch.float32, device=device)
    yv = torch.tensor(yv, dtype=torch.float32, device=device)
    best, state, stale, history = float('inf'), None, 0, []
    for epoch in range(epochs):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item()*len(xb))
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(xv), yv).item()
        history.append({'epoch': epoch+1, 'train_loss': sum(losses)/len(x), 'val_loss': vl})
        if vl < best - 1e-5:
            best, stale = vl, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break
    model.load_state_dict(state)
    return model, history


def score(y, p):
    pred = (p >= .5).astype(int)
    return {'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'roc_auc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            'log_loss': float(log_loss(y, p, labels=[0, 1])),
            'brier': float(brier_score_loss(y, p))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ticker', default='SPY')
    parser.add_argument('--start', default='2010-01-01')
    parser.add_argument('--end', default='2026-01-01', help='exclusive end date')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--csv', help='Date,Open,High,Low,Close,Volume (consistent adjusted prices)')
    source.add_argument('--synthetic', action='store_true')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', default='runs/latest')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    df = load_prices(args.ticker, args.start, args.end, args.csv, args.synthetic, args.seed)
    train, val, test = chronological_split(make_features(df))
    if any(s.target.nunique() < 2 for s in (train, val, test)):
        raise ValueError('Each split must contain both target classes.')
    scaler = StandardScaler().fit(train[FEATURES])
    x, xv, xt = [scaler.transform(s[FEATURES]) for s in (train, val, test)]
    y, yv, yt = [s.target.to_numpy() for s in (train, val, test)]
    lr = LogisticRegression(max_iter=1000, random_state=args.seed).fit(x, y)
    model, history = train_mlp(x, y, xv, yv, args.seed, args.epochs, args.device)
    model.eval()
    with torch.no_grad():
        p = model(torch.tensor(xt, dtype=torch.float32, device=args.device)).sigmoid().cpu().numpy()
    predictions = {'train_up_rate': np.full(len(test), y.mean()),
                   'logistic_regression': lr.predict_proba(xt)[:, 1], 'pytorch_mlp': p}
    report = {'source': 'SYNTHETIC (not market data)' if args.synthetic else ('CSV' if args.csv else 'Yahoo Finance via yfinance'),
              'config': vars(args), 'features': FEATURES,
              'splits': {name: {'rows': len(s), 'start': str(s.index[0].date()),
                                'end': str(s.index[-1].date()), 'up_rate': float(s.target.mean())}
                         for name, s in zip(['train', 'validation', 'test'], [train, val, test])},
              'epochs_run': len(history), 'test_metrics': {k: score(yt, v) for k, v in predictions.items()}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    pd.DataFrame(history).to_csv(out/'training.csv', index=False)
    result = test[['target_date', 'target', 'next_return']].copy()
    for k, v in predictions.items():
        result[k] = v
    result.to_csv(out/'predictions.csv', index_label='feature_date')
    torch.save({'state_dict': model.state_dict(), 'features': FEATURES,
                'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist()}, out/'model.pt')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h.epoch, h.train_loss, label='Training')
    ax.plot(h.epoch, h.val_loss, label='Validation')
    ax.set(xlabel='Epoch', ylabel='Binary cross entropy', title='Learning curves' + (' (synthetic)' if args.synthetic else ''))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'learning_curves.png', dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
