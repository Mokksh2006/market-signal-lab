"""Read-only local dashboard, fold-progress runner, and static snapshot exporter."""
import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
PAGE = ROOT / 'docs' / 'index.html'
LIVE = RUNS / '.dashboard-live'
METRICS = ('accuracy', 'balanced_accuracy', 'roc_auc', 'log_loss', 'brier')
BENCH = ('parameters','epochs_run','training_seconds','seconds_per_epoch','batch_1_median_ms','batch_1_p95_ms','batch_1_samples_per_second','batch_64_median_ms','batch_64_p95_ms','batch_64_samples_per_second')

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def numeric(d, keys):
    return {k: d[k] for k in keys if isinstance(d.get(k), (int, float))}

def stage(report):
    if 'cross_minus_own' in report: return 'cross'
    if 'mean_benchmark' in report: return 'sequence'
    if 'mean_fold_metrics' in report: return 'walk'
    return 'baseline'

def fold_line(line):
    m = re.match(r'Fold (\d+):\s*(.*)', line)
    if not m: return None
    return {'fold':int(m[1]), 'text':line.strip()[:500]}

def normalize(report, name, fold_rows=(), origin='Local metrics.json'):
    config = report.get('config', {})
    split = report.get('test_span', report.get('splits', {}).get('test', {}))
    raw = report.get('mean_fold_metrics',report.get('test_metrics',{}))
    return dict(id=name, ticker=config.get('ticker','Unknown'), stage=stage(report),
        synthetic=bool(config.get('synthetic')) or 'synthetic' in report.get('source','').lower(),
        source=report.get('source','Unknown'), origin=origin,
        config={k:config[k] for k in ('start','end','seed','epochs','device','threads','lookback','initial_train','val_size','test_size') if k in config},
        fold_count=report.get('fold_count',1), observations=report.get('test_observations',split.get('rows',0)),
        span={k:split[k] for k in ('start','end','last_target') if k in split},
        metrics={k:numeric(v,METRICS) for k,v in raw.items()},
        benchmark={k:numeric(v,BENCH) for k,v in report.get('mean_benchmark',{}).items()},
        fold_metrics=list(fold_rows),
        features=report.get('features',[]),
        context=report.get('context_symbols',[]))

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def atomic(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(obj,allow_nan=False),encoding='utf-8'); temp.replace(path)

def from_folder(path):
    report=read_json(path/'metrics.json'); rows=[]
    if (path/'fold_metrics.csv').exists():
        with (path/'fold_metrics.csv').open(newline='',encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                rows.append({'fold':int(float(row['fold'])),'model':row['model'], **{k:float(row[k]) for k in METRICS if row.get(k)}})
    return normalize(report,path.name,rows)

def embedded():
    s=PAGE.read_text(encoding='utf-8')
    return json.loads(s.split('/* SNAPSHOT_START */',1)[1].split('/* SNAPSHOT_END */',1)[0].strip())

def collect(include_live=True):
    # The bundled snapshot fills in older results if local outputs are absent.
    seed=embedded(); found={(r['stage'],r['ticker'],r['config'].get('device','cpu'),r['synthetic']):r for r in seed['runs']}
    for path in sorted(RUNS.glob('*/metrics.json')):
        try:
            r=from_folder(path.parent); key=(r['stage'],r['ticker'],r['config'].get('device','cpu'),r['synthetic']); found[key]=r
        except (OSError,ValueError,KeyError,TypeError): continue  # file may be mid-write
    jobs=[]
    if include_live:
        for path in sorted(LIVE.glob('*.json')):
            try: jobs.append(read_json(path))
            except (OSError,ValueError): continue
    return {'updated':now(),'runs':list(found.values()),'jobs':sorted(jobs,key=lambda j:j['started'],reverse=True)[:20]}

def publish():
    data=collect(False); data['runs']=[r for r in data['runs'] if not r['synthetic']]
    html=PAGE.read_text(encoding='utf-8'); a,b=html.split('/* SNAPSHOT_START */',1); _,c=b.split('/* SNAPSHOT_END */',1)
    payload=json.dumps(data,allow_nan=False).replace('<','\\u003c')
    PAGE.write_text(a+'/* SNAPSHOT_START */'+payload+'/* SNAPSHOT_END */'+c,encoding='utf-8')
    print(f'Published {len(data["runs"])} real-data run summaries in docs/index.html. Review before committing.')

def serve(port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?',1)[0]
            if path in ('/','/index.html'): body=PAGE.read_bytes(); mime='text/html; charset=utf-8'
            elif path=='/api/data': body=json.dumps(collect(),allow_nan=False).encode(); mime='application/json'
            else: self.send_error(404); return
            self.send_response(200); self.send_header('Content-Type',mime); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
        def log_message(self,*args): pass
    print(f'Open http://127.0.0.1:{port}/?live=1 (Ctrl+C to stop)',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()

def run(args):
    if args and args[0]=='--': args=args[1:]
    if not args or args[0] not in ('market_signal.py','walk_forward.py','sequence_models.py','cross_asset.py'):
        raise SystemExit('Specify a project script, e.g. dashboard.py run cross_asset.py --ticker SPY --out runs/cross_SPY')
    def opt(key,default): return args[args.index(key)+1] if key in args and args.index(key)+1<len(args) else default
    job={'id':uuid.uuid4().hex,'script':args[0],'ticker':opt('--ticker','SPY'),'status':'running','started':now(),'updated':now(),'folds':[], 'synthetic':'--synthetic' in args}
    path=LIVE/(job['id']+'.json'); atomic(path,job)
    proc=None
    try:
        proc=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1)
        for line in proc.stdout:
            print(line,end='',flush=True); fold=fold_line(line)
            if fold: job['folds'].append(fold); job['updated']=now(); atomic(path,job)
        code=proc.wait(); job['status']='complete' if code==0 else 'failed'; job['exit_code']=code
        return code
    except KeyboardInterrupt:
        if proc and proc.poll() is None: proc.terminate(); proc.wait()
        job['status']='cancelled'; return 130
    except Exception:
        job['status']='failed'; raise
    finally:
        job['updated']=now(); atomic(path,job)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('serve'); s.add_argument('--port',type=int,default=8765)
    sub.add_parser('publish'); r=sub.add_parser('run'); r.add_argument('args',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.command=='serve': serve(a.port)
    elif a.command=='publish': publish()
    else: sys.exit(run(a.args))
