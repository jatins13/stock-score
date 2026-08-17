"""Spec for the universe-drain half of `jobs/ingest_news.py`.

The DB half (upserts, dedup) needs Postgres and is verified by running the cron
twice; what is testable offline is the plumbing the drain is made of: reading the
universe CSV, resuming from the progress file, and the NewsData rate window.
"""

from pathlib import Path

from stockscore.jobs import ingest_news as j

UNIVERSE_CSV = (
    "symbol,name,market_cap_cr\n"
    "RELIANCE,Reliance Industries,1783604.66\n"
    "ABC,Alpha Beta Co,1234.00\n"
)


# --------------------------------------------------------------------------
# load_universe
# --------------------------------------------------------------------------


def test_load_universe_parses_symbol_name_mcap(tmp_path):
    p = tmp_path / "universe.csv"
    p.write_text(UNIVERSE_CSV, encoding="utf-8")
    got = j.load_universe(p)
    assert got == [
        ("RELIANCE", "Reliance Industries", "1783604.66"),
        ("ABC", "Alpha Beta Co", "1234.00"),
    ]


def test_load_universe_tolerates_a_comma_in_the_name(tmp_path):
    p = tmp_path / "universe.csv"
    p.write_text("symbol,name,market_cap_cr\nXYZ,Some, Comma Co,99.0\n", encoding="utf-8")
    assert j.load_universe(p) == [("XYZ", "Some, Comma Co", "99.0")]


def test_load_universe_skips_the_header_and_blank_rows(tmp_path):
    p = tmp_path / "universe.csv"
    p.write_text(UNIVERSE_CSV + "\n\n", encoding="utf-8")
    assert len(j.load_universe(p)) == 2


# --------------------------------------------------------------------------
# load_progress / mark_progress
# --------------------------------------------------------------------------


def test_progress_roundtrips_append_only(tmp_path):
    p: Path = tmp_path / "progress.tsv"
    assert j.load_progress(p) == set()
    j.mark_progress(p, "RELIANCE", "Reliance Industries")
    j.mark_progress(p, "ABC", "Alpha Beta Co")
    assert j.load_progress(p) == {"RELIANCE", "ABC"}
    j.mark_progress(p, "DEF", "Def Corp")
    assert j.load_progress(p) == {"RELIANCE", "ABC", "DEF"}


def test_progress_survives_an_unreadable_or_missing_file(tmp_path):
    assert j.load_progress(tmp_path / "nope.tsv") == set()


# --------------------------------------------------------------------------
# WindowPacer — NewsData free tier: 30 credits per rolling 15-minute window
# --------------------------------------------------------------------------


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_pacer_spaces_requests_to_the_rolling_window_interval():
    clock = FakeClock()

    def advance(dt: float) -> None:
        clock.t += dt

    pacer = j.WindowPacer(burst=3, window=6, clock=clock, sleep=advance)

    pacer.wait()  # first request is immediate
    assert clock.t == 0.0

    pacer.wait()  # 2nd: wait the 6/3 = 2s interval
    assert clock.t == 2.0

    pacer.wait()  # 3rd: wait 2s more -> 3 requests inside any 6s window
    assert clock.t == 4.0


def test_pacer_never_sleeps_when_requests_are_already_well_spaced():
    clock = FakeClock(t=100.0)
    slept: list[float] = []
    pacer = j.WindowPacer(burst=3, window=6, clock=clock, sleep=slept.append)

    pacer.wait()  # _last = 100
    clock.t += 10.0  # a lot more than the 2s interval has passed
    pacer.wait()  # delta = 100 + 2 - 110 < 0 -> no sleep
    assert slept == []


def test_the_recovery_sleep_uses_the_configured_window():
    """Regression: `sleep_window` read `pacer.window`, which was never assigned
    — only the `WINDOW` class constant and `self.interval` existed. Every 429
    recovery therefore died with AttributeError instead of waiting, and no test
    reached the path because it called `time.sleep` directly."""
    slept: list[float] = []
    pacer = j.WindowPacer(burst=3, window=6, clock=FakeClock(), sleep=slept.append)

    pacer.sleep_window()

    assert slept == [8.0]  # the configured 6s window, not the real 900s one


# --------------------------------------------------------------------------
# ingest_universe — what a 429 does to progress
# --------------------------------------------------------------------------


class FakeSource:
    """A news adapter whose `search` follows a script of outcomes.

    `True` means "this call is rate-limited", mirroring what NewsDataSource does
    on HTTP 429: return no items AND raise the quota flag.
    """

    name = "fake"

    def __init__(self, script: list[bool]) -> None:
        self.script = list(script)
        self.quota_exhausted = False
        self.calls = 0

    def search(self, query: str, *, days: int = 7):
        self.calls += 1
        limited = self.script.pop(0) if self.script else False
        self.quota_exhausted = limited
        return [] if limited else [f"article for {query}"]


def drain(monkeypatch, tmp_path, source: FakeSource, universe=None):
    """Run `ingest_universe` with the store and the clock stubbed out."""
    monkeypatch.setattr(j, "make_news_source", lambda cfg: source)
    monkeypatch.setattr(j.db, "upsert_instrument", lambda inst: 1)
    monkeypatch.setattr(j.db, "upsert_news", lambda iid, items: (len(items), 0))
    progress = tmp_path / "progress.tsv"
    pacer = j.WindowPacer(burst=3, window=6, clock=FakeClock(), sleep=lambda dt: None)
    result, quota_hit = j.ingest_universe(
        universe or [("RELIANCE", "Reliance Industries", "1")],
        days=7,
        batch=10,
        progress_file=progress,
        pacer=pacer,
    )
    return result, quota_hit, j.load_progress(progress)


def test_a_rate_limit_that_clears_marks_the_symbol_and_continues(monkeypatch, tmp_path):
    source = FakeSource([True, False])  # 429, then fine on the retry

    result, quota_hit, done = drain(monkeypatch, tmp_path, source)

    assert source.calls == 2  # it actually retried rather than dying
    assert quota_hit is False
    assert done == {"RELIANCE"}
    assert result["RELIANCE"] == (1, 0)


def test_a_rate_limit_that_never_clears_leaves_the_symbol_unmarked(monkeypatch, tmp_path):
    """The whole point of the flag. A marked symbol is never revisited, so
    marking one that was quota-stopped would lose its coverage permanently —
    absence and failure must stay distinguishable."""
    source = FakeSource([True] * 5)

    result, quota_hit, done = drain(monkeypatch, tmp_path, source)

    assert quota_hit is True
    assert done == set()  # NOT marked: tomorrow's cron retries it
    assert result == {}


def test_the_drain_stops_at_the_quota_wall_rather_than_burning_the_rest(monkeypatch, tmp_path):
    """One 429 ends the run. Continuing would spend nothing but would mark
    later symbols against a dead quota."""
    source = FakeSource([False, True, True, True])
    universe = [("AAA", "Alpha", "3"), ("BBB", "Beta", "2"), ("CCC", "Gamma", "1")]

    result, quota_hit, done = drain(monkeypatch, tmp_path, source, universe)

    assert quota_hit is True
    assert done == {"AAA"}  # the one that succeeded, and only it
    assert list(result) == ["AAA"]