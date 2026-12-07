import json
from dashboard import normalize, fold_line, from_folder, embedded


def test_snapshot_actual_runs():
    data=embedded()
    assert {'SPY','QQQ','AAPL','NVDA'} <= {r['ticker'] for r in data['runs'] if r['stage']=='sequence'}
    assert not any(r['synthetic'] for r in data['runs'])


def test_normalization_and_private_paths():
    r=normalize({'source':'synthetic','config':{'ticker':'SPY','csv':'secret.csv','out':'private','synthetic':True},'test_metrics':{'train_up_rate':{'accuracy':.5}}},'smoke')
    assert r['synthetic'] and r['stage']=='baseline'
    assert 'csv' not in r['config'] and 'out' not in r['config']


def test_fold_progress():
    assert fold_line('Fold 2: 2017 | pytorch_mlp: 0.50')['fold']==2
    assert fold_line('unrelated message') is None


def test_csv_import(tmp_path):
    (tmp_path/'metrics.json').write_text(json.dumps({'config':{'ticker':'QQQ'},'mean_fold_metrics':{'pytorch_mlp':{'roc_auc':.5}},'fold_count':1,'test_observations':252}))
    (tmp_path/'fold_metrics.csv').write_text('fold,model,roc_auc\n1,pytorch_mlp,0.52\n')
    r=from_folder(tmp_path)
    assert r['stage']=='walk' and r['fold_metrics'][0]['roc_auc']==.52
