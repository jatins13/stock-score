"""A local web front end — pick a ticker, get the report.

    ./venv/bin/python -m stockscore.web        # then open http://127.0.0.1:8000

This module adds **no pipeline logic whatsoever**. It parses a symbol, calls
`run_analysis`, and serves files out of `report_dir` — the exact three things
`run.py` does, over HTTP instead of argv. That is the whole reason it is allowed
to exist next to doc 2 §02's "no services and no daemon": the boundary
`run_analysis(inst, force=...)` never mentions HTTP (see its docstring), so a
second caller costs nothing and proves the claim rather than weakening it. The
moment this file needs to know what a dimension is, the boundary has leaked.

Two mechanics worth knowing before editing:

* **The run endpoint is `def`, not `async def`, and must stay that way.**
  `BaseAnalyzer.run` calls `asyncio.run` for the source fan-out, and
  `asyncio.run` inside an already-running loop raises. A sync endpoint is
  handed to Starlette's worker threadpool, where there is no loop and the call
  is legal. This is not a style preference; `async def` here breaks every run.
* **A run blocks its request** — a cold fetch plus the LLM plane is tens of
  seconds. No queue, no job table, no polling: the browser holds the connection
  and shows a spinner. A local single-user tool does not need a scheduler, and
  adding one would put pipeline state somewhere other than `analysis_run`.
"""

import argparse
import re
from datetime import date
from html import escape
from typing import Any

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from stockscore import db, report
from stockscore.analyzer import run_analysis
from stockscore.config import settings
from stockscore.instrument import equity

#: Tickers only. The date half of a report path is typed as `date` below and so
#: cannot carry a traversal, which leaves the symbol as the one untrusted
#: segment — reject anything that is not one before it reaches a filesystem
#: path, a SQL parameter, or the market API.
SYMBOL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,23}$")

app = FastAPI(title="StockScore", docs_url=None, redoc_url=None)


# --------------------------------------------------------------------------
# the API
# --------------------------------------------------------------------------


class RunRequest(BaseModel):
    """JSON, not a form. `Form(...)` would need `python-multipart`, which plain
    `fastapi` does not install — and it would fail at request time, not install
    time, which is the worst moment to learn about a missing dependency."""

    symbol: str
    market: str = "NSE"
    force: bool = False


class RunResponse(BaseModel):
    symbol: str
    run_date: date
    confidence: float
    band: int | None = None
    report_url: str | None = None
    from_cache: bool = False
    #: passed straight through so the page can show what fell back. Same list
    #: `run.py` prints to stderr — the UI must not be quieter than the CLI.
    degraded: list[str] = []


@app.post("/api/run")
def api_run(req: RunRequest) -> RunResponse:
    """Run the pipeline for one symbol. SYNC ON PURPOSE — see the module
    docstring; `async def` here would raise inside `asyncio.run`."""
    symbol = _clean_symbol(req.symbol)
    try:
        db.init_schema()  # idempotent, exactly as run.py:36 does it
        result = run_analysis(equity(symbol, market=req.market), force=req.force)
    except psycopg.OperationalError as exc:
        raise HTTPException(
            503, f"Postgres unreachable — run `docker compose up -d`. ({exc})"
        ) from exc
    except Exception as exc:
        # A dead ticker or a source outage is a 502, not a traceback in the
        # browser. The message is the useful part, so pass it through.
        raise HTTPException(502, f"{symbol}: {type(exc).__name__}: {exc}") from exc

    band = (result.verdict or {}).get("score", {}).get("band")
    return RunResponse(
        symbol=symbol,
        run_date=result.run_date,
        confidence=result.confidence,
        band=band,
        report_url=f"/report/{symbol}/{result.run_date}" if result.report_path else None,
        from_cache=result.from_cache,
        degraded=result.degraded,
    )


@app.get("/report/{symbol}/{run_date}")
def get_report(symbol: str, run_date: date) -> FileResponse:
    """Serve one saved report.

    Addressed by (symbol, date) rather than by the stored `artifact_path`: the
    stem is reconstructed the same way `report.save` builds it, so a row whose
    path came from another machine cannot point this at an arbitrary file.
    """
    out_dir = settings().report_dir.resolve()
    path = (out_dir / f"{_clean_symbol(symbol).replace('.', '_')}_{run_date}.html").resolve()
    if not path.is_relative_to(out_dir) or not path.is_file():
        raise HTTPException(404, f"no report for {symbol} on {run_date}")
    return FileResponse(path, media_type="text/html")


def _clean_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if not SYMBOL_RE.match(cleaned):
        raise HTTPException(422, f"{symbol!r} is not a ticker")
    return cleaned


# --------------------------------------------------------------------------
# the page
# --------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    try:
        runs, symbols = db.recent_runs(), _suggestions()
    except psycopg.OperationalError:
        # doc 5 §02's rule applied to the shell: a section is never blank, and
        # neither is this page. An unreachable store is information — name it
        # and name the command that fixes it.
        return HTMLResponse(_page(banner=_BANNER, rows="", symbols=[]))
    return HTMLResponse(_page(banner="", rows=_rows(runs), symbols=symbols))


def _suggestions() -> list[str]:
    """Everything ever analysed, plus the hand-curated lists from `Settings`, so
    the box is useful on a first run and grows with use."""
    cfg = settings()
    return sorted(set(db.known_symbols()) | set(cfg.peer_lists) | set(cfg.news_queries))


def _rows(runs: list[dict[str, Any]]) -> str:
    cells = []
    for run in runs:
        band = run["band"] or "—"
        conf = f"{run['confidence']:.0%}" if run["confidence"] is not None else "—"
        flag = ' <span class="badge stale">degraded</span>' if run["status"] != "ok" else ""
        cells.append(
            f'<tr><td><a href="/report/{escape(run["symbol"])}/{run["trading_date"]}">'
            f'{escape(run["symbol"])}</a>{flag}<div class="k">'
            f'{escape(run["name"] or "")}</div></td>'
            f"<td>{run['trading_date']}</td><td>{escape(str(band))}</td><td>{conf}</td></tr>"
        )
    if not cells:
        return '<tr><td colspan="4" class="empty">no runs yet</td></tr>'
    return "".join(cells)


_BANNER = (
    '<p class="alarm">Postgres is unreachable, so past runs cannot be listed and '
    "a new run will fail. Start it with <code>docker compose up -d</code>, then "
    "reload.</p>"
)

#: Only what the shell adds. Everything else — the palette, the tables, the
#: status panels — is inherited from `report.CSS`, so the page and the report it
#: frames cannot drift apart into two different-looking dark themes.
_PAGE_CSS = """
body { max-width: 880px; }
form { display: flex; gap: 10px; flex-wrap: wrap; align-items: center;
       background: var(--surface); border: 1px solid var(--edge); border-radius: 12px;
       padding: 14px 16px; margin: 22px 0 6px; }
input[type=text] { flex: 1; min-width: 220px; font: inherit; padding: 10px 13px;
                   color: var(--ink); background: var(--plane);
                   border: 1px solid var(--edge); border-radius: 8px; }
input[type=text]::placeholder { color: var(--muted); }
input[type=text]:focus { outline: none; border-color: var(--accent); }
button { font: inherit; font-weight: 600; padding: 10px 22px; border: 0; border-radius: 8px;
         background: var(--accent); color: #fff; cursor: pointer; }
button:hover { filter: brightness(1.1); }
button:disabled { background: var(--raised); color: var(--muted); cursor: progress; }
label.force { color: var(--muted); font-size: 13px; }
td .k { font-size: 11px; color: var(--muted); }
#out:empty { display: none; }
/* The report inside is its own dark document; the surface behind it matters
   only for the moment before it paints. */
iframe { width: 100%; height: 80vh; border: 1px solid var(--edge); border-radius: 12px;
         margin-top: 14px; background: var(--plane); }
.ok { background: rgba(12,163,12,.09); border: 1px solid rgba(12,163,12,.32);
      border-left: 3px solid var(--good); border-radius: 10px;
      padding: 12px 16px; margin: 16px 0; font-size: 13px; }
"""

_SCRIPT = """
const form = document.getElementById('run');
const out  = document.getElementById('out');
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const button = form.querySelector('button');
  const symbol = form.symbol.value.trim();
  if (!symbol) return;
  button.disabled = true;
  button.textContent = 'Running\\u2026';
  out.innerHTML = '<p class="warn">Analysing ' + symbol + '. A cold run fetches ' +
                  'prices, peers and the LLM plane \\u2014 tens of seconds is normal.</p>';
  try {
    const res  = await fetch('/api/run', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({symbol: symbol, force: form.force.checked}),
    });
    const body = await res.json();
    if (!res.ok) { out.innerHTML = '<p class="alarm">' + esc(body.detail) + '</p>'; return; }
    let html = '<p class="ok"><strong>' + esc(body.symbol) + '</strong> \\u2014 ' +
               (body.band ? 'band ' + body.band + '/10, ' : '') +
               'confidence ' + Math.round(body.confidence * 100) + '%' +
               (body.from_cache ? ' (today\\u2019s cached run \\u2014 tick Force to redo)' : '') +
               ' \\u00b7 <a href="' + body.report_url + '" target="_blank">' +
               'open full report</a></p>';
    if (body.degraded.length) {
      html += '<p class="warn"><strong>Degraded:</strong><br>' +
              body.degraded.map(esc).join('<br>') + '</p>';
    }
    if (body.report_url) html += '<iframe src="' + body.report_url + '"></iframe>';
    out.innerHTML = html;
  } catch (err) {
    out.innerHTML = '<p class="alarm">' + esc(String(err)) + '</p>';
  } finally {
    button.disabled = false;
    button.textContent = 'Analyse';
  }
});
function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
"""


def _page(*, banner: str, rows: str, symbols: list[str]) -> str:
    options = "".join(f'<option value="{escape(s)}">' for s in symbols)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>StockScore</title><style>{report.CSS}{_PAGE_CSS}</style></head><body>
<h1>StockScore</h1>
<p class="sub">Pick a ticker. Code owns the numbers; the model only arranges them.</p>
{banner}
<form id="run" autocomplete="off">
  <input type="text" name="symbol" list="symbols" placeholder="RELIANCE.NS" aria-label="ticker"/>
  <datalist id="symbols">{options}</datalist>
  <label class="force"><input type="checkbox" name="force"/> Force recompute</label>
  <button type="submit">Analyse</button>
</form>
<div id="out"></div>
<h2>Recent runs</h2>
<table><thead><tr><th>Instrument</th><th>Run</th><th>Band</th><th>Confidence</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="foot">Informational only — not investment advice.</p>
<script>{_SCRIPT}</script></body></html>"""


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stockscore.web", description="Serve the local UI.")
    parser.add_argument("--host", default="127.0.0.1", help="loopback by default")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import uvicorn

    print(f"StockScore UI on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
