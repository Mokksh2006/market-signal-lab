import numpy as np
from market_signal import load_prices, make_features
from walk_forward import expanding_splits, evaluate_fold, metrics


def data():
    return make_features(load_prices('SPY','2010-01-01','2026-01-01',synthetic=True))


def test_boundaries_and_nonoverlapping_test_blocks():
    f = data()
    folds = list(expanding_splits(f,500,100,100))
    seen = set()
    previous_train = 0
    for train,val,test in folds:
        assert train.target_date.max() < val.index.min()
        assert val.target_date.max() < test.index.min()
        assert len(train) > previous_train
        assert len(test) == 100
        assert not seen.intersection(test.index)
        seen.update(test.index)
        previous_train = len(train)
    assert len(seen) == len(folds)*100


def test_fold_prediction_smoke():
    train,val,test = next(expanding_splits(data(),300,100,100))
    pred,history = evaluate_fold(train,val,test,42,2,'cpu')
    assert pred.index.equals(test.index)
    assert len(history)==2
    for name, m in metrics(pred).items():
        assert all(np.isfinite(v) for v in m.values())
        assert pred[name].between(0,1).all()
