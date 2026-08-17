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