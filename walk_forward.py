"""Expanding-window evaluation using the existing Market Signal Lab models."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from market_signal import FEATURES, load_prices, make_features, score, train_mlp


def expanding_splits(features, initial_train=1260, val_size=252, test_size=252):
    """Yield full, nonoverlapping test blocks; purge labels at each boundary."""
    if min(initial_train, val_size, test_size) < 2:
        raise ValueError('Window sizes must be at least two observations.')
    if len(features) < initial_train + val_size + test_size:
        raise ValueError('Not enough observations for one complete fold.')
    if not features.index.is_monotonic_increasing or features.index.has_duplicates:
        raise ValueError('Features must have unique, increasing dates.')
    for a in range(initial_train, len(features)-val_size-test_size+1, test_size):
        b, c = a+val_size, a+val_size+test_size
        train = features.iloc[:a]
        val = features.iloc[a:b]
        test = features.iloc[b:c]
        train = train.loc[train.target_date < val.index[0]]
        val = val.loc[val.target_date < test.index[0]]
        # End of a test block may use the next day's label; that label is
        # scored only after it becomes known. The next fold's train/val
        # boundaries are independently purged.
        yield train, val, test


def evaluate_fold(train, val, test, seed, epochs, device):
    if any(s.target.nunique() < 2 for s in (train, val, test)):
        raise ValueError('Each partition must contain both classes.')
    scaler = StandardScaler().fit(train[FEATURES])
    x, xv, xt = [scaler.transform(s[FEATURES]) for s in (train, val, test)]
    y, yv = [s.target.to_numpy() for s in (train, val)]
    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(x, y)
    model, history = train_mlp(x, y, xv, yv, seed, epochs, device)
    model.eval()
    with torch.no_grad():
        p = model(torch.tensor(xt, dtype=torch.float32, device=device)).sigmoid().cpu().numpy()
    result = test[['target_date', 'target', 'next_return']].copy()
    result['train_up_rate'] = y.mean()
    result['logistic_regression'] = lr.predict_proba(xt)[:, 1]
    result['pytorch_mlp'] = p
    return result, history


MODELS = ('train_up_rate', 'logistic_regression', 'pytorch_mlp')


def metrics(frame):
    return {name: score(frame.target.to_numpy(), frame[name].to_numpy()) for name in MODELS}


def span(s):
    return {'rows': len(s), 'start': str(s.index[0].date()), 'end': str(s.index[-1].date()),
            'last_target': str(s.target_date.max().date())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ticker', default='SPY')
    parser.add_argument('--start', default='2010-01-01')
    parser.add_argument('--end', default='2026-01-01', help='Exclusive end; 2026 reserved for future holdout.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--csv')
    source.add_argument('--synthetic', action='store_true')
    parser.add_argument('--initial-train', type=int, default=1260)
    parser.add_argument('--val-size', type=int, default=252)
    parser.add_argument('--test-size', type=int, default=252)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--out', default='runs/walk_spy')
    args = parser.parse_args()
    if args.epochs < 1 or min(args.initial_train,args.val_size,args.test_size) < 2:
        parser.error('Epochs must be positive; windows must have at least two rows.')
    if pd.Timestamp(args.end) > pd.Timestamp('2026-01-01'):
        parser.error('2026 data is reserved for a separate final evaluation.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    f = make_features(load_prices(args.ticker,args.start,args.end,args.csv,args.synthetic,args.seed))
    # The synthetic loader ignores dates; enforce the same end bound anyway.
    f = f.loc[f.target_date < pd.Timestamp(args.end)]
    folds, predictions, curves, rows = [], [], [], []
    for i, (train,val,test) in enumerate(expanding_splits(f,args.initial_train,args.val_size,args.test_size),1):
        pred, history = evaluate_fold(train,val,test,args.seed,args.epochs,args.device)
        pred['fold'] = i
        predictions.append(pred)
        curves.extend(dict(fold=i, **h) for h in history)
        m = metrics(pred)
        folds.append({'fold': i, 'train': span(train), 'validation': span(val), 'test': span(test),
                      'epochs_run':len(history), 'metrics':m})
        for name, values in m.items():
            rows.append(dict(fold=i, model=name, test_start=str(test.index[0].date()),
                             test_end=str(test.index[-1].date()), **values))
        print(f'Fold {i}: {test.index[0].date()} to {test.index[-1].date()} | MLP AUC {m["pytorch_mlp"]["roc_auc"]:.4f}', flush=True)
    all_pred = pd.concat(predictions)
    assert all_pred.index.is_unique
    table = pd.DataFrame(rows)
    summary = {'source': 'SYNTHETIC (not market data)' if args.synthetic else ('CSV' if args.csv else 'Yahoo Finance via yfinance'),
               'config': vars(args), 'features': FEATURES, 'fold_count':len(folds),
               'test_observations':len(all_pred), 'test_span':span(all_pred),
               'unused_trailing_rows':int((f.index > all_pred.index[-1]).sum()),
               'pooled_metrics':metrics(all_pred),
               'mean_fold_metrics':table.groupby('model')[['accuracy','balanced_accuracy','roc_auc','log_loss','brier']].mean().to_dict(orient='index'),
               'folds':folds}
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    table.to_csv(out/'fold_metrics.csv',index=False)
    all_pred.to_csv(out/'predictions.csv',index_label='feature_date')
    pd.DataFrame(curves).to_csv(out/'training.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9,4))
    for name, group in table.groupby('model'):
        ax.plot(group.fold,group.roc_auc,marker='o',label=name)
    ax.axhline(.5,color='gray',linestyle='--',linewidth=1)
    ax.set(xlabel='Test fold (chronological)',ylabel='ROC-AUC',title=f'{args.ticker}: expanding-window evaluation'+(' (synthetic)' if args.synthetic else ''))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'fold_auc.png',dpi=150)
    plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='folds'},indent=2))


if __name__=='__main__':
    main()
