# Market Signal Lab: research dashboard

A dependency-free, static HTML/JavaScript research dashboard and a Python standard-library local monitor. The bundled snapshot contains the **actual terminal results** from three walk-forward and four sequence-model runs shared by Mokksh. Fold AUC values in that snapshot are rounded to four decimals, as printed in the terminal; local CSV imports preserve full precision. No cross-asset outcomes have been invented. Synthetic runs are excluded from the recruiter-facing results.

## Local live dashboard

Extract into the project root alongside `market_signal.py`, `walk_forward.py`, `sequence_models.py` and `cross_asset.py`. Activate the existing virtual environment in PowerShell. In one terminal:

```powershell
python dashboard.py serve
```

Open http://127.0.0.1:8765/?live=1 in a browser. Keep that terminal open. The server binds only to localhost and exposes a read-only dashboard; no browser-triggered execution.

In a second terminal (activate `.venv` there as well), run experiments via the wrapper:

```powershell
python dashboard.py run cross_asset.py --ticker SPY --epochs 100 --out runs/cross_SPY
```

For all four assets, if they are not already completed:

```powershell
foreach ($ticker in @('SPY','QQQ','AAPL','NVDA')) {
    python dashboard.py run cross_asset.py --ticker $ticker --epochs 100 --out "runs/cross_$ticker"
    if ($LASTEXITCODE -ne 0) { break }
}
```

The wrapper streams the normal terminal output and captures completed fold AUC for charts and job status, updated in the browser approximately every two seconds. It does not expose per-epoch training loss live or capture an already-running unwrapped process. Existing experiments run normally and appear in the explorer when their `metrics.json` is written. Do not duplicate an experiment that is already running. Do not close the wrapper mid-run; Ctrl+C cancels it. Abruptly killed processes may leave a stale running status.

## Public dashboard on GitHub Pages

When your experiments finish, generate a refreshed snapshot:

```powershell
python dashboard.py publish
git add dashboard.py DASHBOARD.md docs/index.html tests/test_dashboard.py
git commit -m "Add interactive research dashboard and experiment monitor"
git push origin main
```

In your GitHub repository, open **Settings > Pages**. Select **Deploy from a branch**, **main**, and **/docs**, then save. Once GitHub reports a successful deployment, your expected URL is `https://mokksh2006.github.io/market-signal-lab/`. If Pages is unavailable for the repository visibility or account, use a public repository or a supported plan. Add the link to your README and resume after verifying it opens publicly.

The public version is a static snapshot: no Python installation, backend, or external chart library is required. It will not stream data from your laptop or execute models; refresh the snapshot and push after each new experiment. The exporter copies selected metric fields, benchmark summaries, features and fold-level metrics only; it excludes raw price/prediction CSVs, local file paths from configs, job logs and synthetic results. Review the snapshot before publication. For duplicate runs with the same stage/asset/device, the last folder alphabetically takes precedence. Different devices are separated. Local smoke tests do not replace real market data. The charts do not establish statistical significance or trading profitability.

## Tests

```powershell
python -m pytest -q tests/test_dashboard.py
```
