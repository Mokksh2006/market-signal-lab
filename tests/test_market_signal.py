import numpy as np
import pandas as pd
from market_signal import FEATURES, chronological_split, load_prices, make_features, train_mlp


def prices():
    return load_prices('SPY', '2010-01-01', '2026-01-01', synthetic=True)


def test_future_prices_do_not_change_past_features():
    df = prices()
    cutoff = df.index[300]
    before = make_features(df)
    df.loc[df.index > cutoff, ['Open', 'High', 'Low', 'Close']] *= 3
    after = make_features(df)
    pd.testing.assert_frame_equal(before.loc[:cutoff, FEATURES], after.loc[:cutoff, FEATURES])


def test_target_and_last_observation():
    df = prices()
    f = make_features(df)
    date = f.index[0]
    next_date = f.loc[date, 'target_date']
    expected = df.loc[next_date, 'Close'] / df.loc[date, 'Close'] - 1
    assert np.isclose(f.loc[date, 'next_return'], expected)
    assert f.loc[date, 'target'] == int(expected > 0)
    assert df.index[-1] not in f.index


def test_split_purges_boundary_labels():
    train, val, test = chronological_split(make_features(prices()))
    assert train.target_date.max() < val.index.min()
    assert val.target_date.max() < test.index.min()
    assert not train.index.intersection(test.index).size


def test_training_smoke():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 10))
    y = (x[:, 0] > 0).astype(int)
    model, history = train_mlp(x[:96], y[:96], x[96:], y[96:], 42, 2, 'cpu')
    assert len(history) == 2
    assert all(np.isfinite(row['val_loss']) for row in history)
