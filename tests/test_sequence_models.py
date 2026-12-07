import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from market_signal import FEATURES, load_prices, make_features
from walk_forward import expanding_splits
from sequence_models import RecurrentClassifier, build_windows, fold_inputs, evaluate_fold, MODELS


def data():
    return make_features(load_prices('SPY','2010-01-01','2026-01-01',synthetic=True))


def test_recurrent_shapes_and_parameter_counts():
    x = torch.zeros(4, 30, 10)
    lstm, gru = RecurrentClassifier(10, 'lstm'), RecurrentClassifier(10, 'gru')
    assert lstm(x).shape == gru(x).shape == (4,)
    assert sum(p.numel() for p in lstm.parameters()) == 1809
    assert sum(p.numel() for p in gru.parameters()) == 1361


def test_windows_end_at_current_session_and_ignore_future():
    f = data()
    train, val, test = next(expanding_splits(f,300,100,100))
    scaler = StandardScaler().fit(train[FEATURES])
    endpoint = test.iloc[:1]
    p = f.index.get_loc(endpoint.index[0])
    actual = build_windows(f, endpoint, scaler, 30)
    expected = scaler.transform(f.iloc[p-29:p+1][FEATURES])
    np.testing.assert_allclose(actual[0], expected, rtol=1e-6, atol=1e-6)
    changed = f.copy()
    changed.loc[changed.index > endpoint.index[0], FEATURES] = 1e6
    np.testing.assert_array_equal(actual, build_windows(changed, endpoint, scaler, 30))


def test_alignment_and_training_only_scaling():
    f = data()
    train, val, test = next(expanding_splits(f,300,100,100))
    windows, labels, aligned = fold_inputs(f, train,val,test,30)
    assert len(aligned) == len(train)-29
    assert [len(w) for w in windows] == [len(aligned),len(val),len(test)]
    changed = f.copy()
    changed.loc[changed.index >= val.index[0], FEATURES] = 1e6
    w2, _, _ = fold_inputs(changed, train,val,test,30)
    np.testing.assert_array_equal(windows[0], w2[0])
    np.testing.assert_array_equal(labels[-1], test.target.to_numpy())


def test_sequence_fold_smoke():
    torch.set_num_threads(1)
    f = data()
    train,val,test = next(expanding_splits(f,300,100,100))
    pred,hist,perf,_ = evaluate_fold(f,train,val,test,30,42,2,'cpu',3)
    assert pred.index.equals(test.index)
    for name in MODELS:
        assert pred[name].between(0,1).all()
    assert len(hist)==6 and len(perf)==3
    assert all(r['training_seconds'] > 0 and r['batch_1_median_ms'] > 0 for r in perf)
