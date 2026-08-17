"""The web shell — routing, validation and the threadpool contract.

Offline like the rest of the suite: `run_analysis` and every `db` call the page
makes are monkeypatched, so these tests exercise the shell and nothing behind
it. That is the right scope — the pipeline has its own tests, and this module
is supposed to contain no pipeline logic to test.
"""

import asyncio
from datetime import date
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from stockscore import web
from stockscore.analyzer import AnalysisResult

RUN_DATE = date(2026, 8, 17)


@pytest.fixture
def client() -> TestClient:
    return TestClient(web.app)


@pytest.fixture(autouse=True)
def _no_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web.db, "init_schema", lambda: None)
    monkeypatch.setattr(web.db, "recent_runs", lambda *a, **k: [])
    monkeypatch.setattr(web.db, "known_symbols", lambda: ["RELIANCE.NS"])


def fake_run(**overrides: object):
    """A `run_analysis` stand-in that goes through `asyncio.run`, exactly as the
    real one does.

    That detail is the entire point of this helper. A plain stub would pass
    whether the endpoint is `def` or `async def`, because it never touches a
    loop — so it would happily green-light the one change that breaks every
    run in production.
    """

    def _run(inst, *, force: bool = False) -> AnalysisResult:
        asyncio.run(asyncio.sleep(0))
        return AnalysisResult(
            **{
                "instrument": inst,
                "run_date": RUN_DATE,
                "confidence": 0.82,
                "verdict": {"score": {"band": 7}},
                "report_path": "out/x.html",
                "degraded": [],
                **overrides,
            }
        )

    return _run


# -- the threadpool contract -----------------------------------------------


def test_run_endpoint_survives_asyncio_run(client, monkeypatch):
    """`BaseAnalyzer.run` calls `asyncio.run`, which raises inside a running
    loop. The endpoint must therefore be sync so Starlette hands it to a worker
    thread — this test fails loudly the day someone types `async def`."""
    monkeypatch.setattr(web, "run_analysis", fake_run())

    res = client.post("/api/run", json={"symbol": "RELIANCE.NS"})

    assert res.status_code == 200
    assert res.json() == {
        "symbol": "RELIANCE.NS",
        "run_date": "2026-08-17",
        "confidence": 0.82,
        "band": 7,
        "report_url": "/report/RELIANCE.NS/2026-08-17",
        "from_cache": False,
        "degraded": [],
    }


# -- what the shell passes through -----------------------------------------


def test_symbol_is_normalised_before_it_reaches_the_pipeline(client, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        web,
        "run_analysis",
        lambda inst, **kw: (seen.append(inst.symbol), fake_run()(inst, **kw))[1],
    )

    client.post("/api/run", json={"symbol": "  reliance.ns  "})

    assert seen == ["RELIANCE.NS"]


def test_force_reaches_run_analysis(client, monkeypatch):
    seen: dict[str, bool] = {}
    monkeypatch.setattr(
        web,
        "run_analysis",
        lambda inst, *, force=False: (seen.update(force=force), fake_run()(inst))[1],
    )

    client.post("/api/run", json={"symbol": "BEL.NS", "force": True})

    assert seen == {"force": True}


def test_degradations_are_not_swallowed(client, monkeypatch):
    """The CLI prints these to stderr. A UI that is quieter than the CLI is a
    UI that hides exactly the thing this project exists to surface."""
    monkeypatch.setattr(web, "run_analysis", fake_run(degraded=["news: sentiment unavailable"]))

    body = client.post("/api/run", json={"symbol": "BEL.NS"}).json()

    assert body["degraded"] == ["news: sentiment unavailable"]


def test_no_verdict_means_no_band_not_a_zero(client, monkeypatch):
    """MISSING must never render as a number — the same rule the scoring plane
    obeys applies to the wire format."""
    monkeypatch.setattr(web, "run_analysis", fake_run(verdict=None))

    assert client.post("/api/run", json={"symbol": "BEL.NS"}).json()["band"] is None


def test_a_report_that_was_never_written_yields_no_url(client, monkeypatch):
    monkeypatch.setattr(web, "run_analysis", fake_run(report_path=None))

    assert client.post("/api/run", json={"symbol": "BEL.NS"}).json()["report_url"] is None


# -- failure modes ---------------------------------------------------------


@pytest.mark.parametrize("symbol", ["", "   ", "../etc/passwd", "REL IANCE", "A" * 40, "x;drop"])
def test_junk_symbols_are_rejected(client, monkeypatch, symbol):
    monkeypatch.setattr(web, "run_analysis", fake_run())

    assert client.post("/api/run", json={"symbol": symbol}).status_code == 422


def test_postgres_down_is_a_503_naming_the_fix(client, monkeypatch):
    def _boom() -> None:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(web.db, "init_schema", _boom)

    res = client.post("/api/run", json={"symbol": "BEL.NS"})

    assert res.status_code == 503
    assert "docker compose up -d" in res.json()["detail"]


def test_a_dead_ticker_is_a_502_not_a_traceback(client, monkeypatch):
    def _boom(inst, **kw) -> AnalysisResult:
        raise RuntimeError("market fetch failed outright")

    monkeypatch.setattr(web, "run_analysis", _boom)

    res = client.post("/api/run", json={"symbol": "NOSUCH.NS"})

    assert res.status_code == 502
    assert "market fetch failed outright" in res.json()["detail"]


# -- serving the artifact --------------------------------------------------


def test_report_is_served_from_the_report_dir(client, monkeypatch, tmp_path):
    out = _point_report_dir_at(monkeypatch, tmp_path)
    (out / "RELIANCE_NSE_2026-08-17.html").write_text("<h1>report</h1>", encoding="utf-8")

    res = client.get("/report/RELIANCE.NS/2026-08-17")

    assert res.status_code == 200
    assert "<h1>report</h1>" in res.text


def test_missing_report_is_a_404(client, monkeypatch, tmp_path):
    _point_report_dir_at(monkeypatch, tmp_path)

    assert client.get("/report/RELIANCE.NS/2026-08-17").status_code == 404


@pytest.mark.parametrize("symbol", ["..%2f..%2fetc%2fpasswd", "%2e%2e", "a/../../../etc/passwd"])
def test_report_path_cannot_escape_the_report_dir(client, monkeypatch, tmp_path, symbol):
    """The date segment is typed `date` and so cannot carry a traversal; the
    symbol is the only untrusted half, and `SYMBOL_RE` is what stops it."""
    _point_report_dir_at(monkeypatch, tmp_path)
    (tmp_path / "secret.html").write_text("secret", encoding="utf-8")

    res = client.get(f"/report/{symbol}/2026-08-17")

    assert res.status_code in (404, 422)
    assert "secret" not in res.text


def _point_report_dir_at(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Returns the served directory, with a sibling left outside it — a
    traversal test needs somewhere to try to escape TO."""
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    cfg = web.settings().model_copy(update={"report_dir": out})
    monkeypatch.setattr(web, "settings", lambda: cfg)
    return out


# -- the page --------------------------------------------------------------


def test_index_lists_past_runs(client, monkeypatch):
    monkeypatch.setattr(
        web.db,
        "recent_runs",
        lambda *a, **k: [
            {
                "symbol": "RELIANCE.NS",
                "market": "NSE",
                "name": "Reliance Industries Limited",
                "trading_date": RUN_DATE,
                "confidence": 0.82,
                "status": "ok",
                "band": "7",
            }
        ],
    )

    body = client.get("/").text

    assert "/report/RELIANCE.NS/2026-08-17" in body
    assert "Reliance Industries Limited" in body
    assert "82%" in body


def test_index_offers_curated_symbols_before_anything_has_been_run(client, monkeypatch):
    """The datalist must be useful on a first run, so it unions the store with
    the hand-curated lists in Settings rather than showing an empty box."""
    monkeypatch.setattr(web.db, "known_symbols", list)

    body = client.get("/").text

    assert 'value="RELIANCE.NS"' in body
    assert "no runs yet" in body


def test_index_still_renders_when_postgres_is_down(client, monkeypatch):
    """doc 5 §02's rule applied to the shell: an unreachable store is
    information, not a traceback."""

    def _boom(*a, **k):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(web.db, "recent_runs", _boom)

    res = client.get("/")

    assert res.status_code == 200
    assert "docker compose up -d" in res.text


def test_index_escapes_instrument_names(client, monkeypatch):
    """Names come from the market provider, i.e. from outside."""
    monkeypatch.setattr(
        web.db,
        "recent_runs",
        lambda *a, **k: [
            {
                "symbol": "EVIL.NS",
                "market": "NSE",
                "name": "<script>alert(1)</script>",
                "trading_date": RUN_DATE,
                "confidence": None,
                "status": "degraded",
                "band": None,
            }
        ],
    )

    body = client.get("/").text

    assert "<script>alert(1)</script>" not in body
    assert "&lt;script&gt;" in body


def test_the_web_shell_holds_no_pipeline_logic():
    """The boundary this module is allowed to exist on: it may call
    `run_analysis` and read the store, and it may not import the compute,
    scoring or reasoning planes. If this fails, the shell has grown an opinion
    about what a dimension means and belongs on the other side of the seam."""
    source = Path(web.__file__).read_text(encoding="utf-8")

    for forbidden in ("stockscore.compute", "stockscore.scoring", "stockscore.reason"):
        assert forbidden not in source
