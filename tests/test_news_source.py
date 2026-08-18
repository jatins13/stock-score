"""Spec for `sources/news.py`.

No network and no database here, same as every other test in this suite. The
DB half of Step 3 (`UNIQUE (url)` idempotency) is verified by running the cron
twice against a real Postgres — see WEEK1.md/README; what is testable offline is
the parsing, and that is where every provider quirk actually lives.
"""

import json
from datetime import UTC, datetime, timedelta

from stockscore.sources import news as n

NOW = datetime(2026, 8, 17, 12, 0, tzinfo=UTC)


def payload(*rows: dict) -> dict:
    return {"status": "success", "totalResults": len(rows), "results": list(rows)}


def article(**overrides) -> dict:
    row = {
        "title": "Reliance Q1 profit rises 8% on retail strength",
        "link": "https://example.com/reliance-q1",
        "pubDate": "2026-08-17 09:12:33",
        "source_id": "example",
        "description": "Retail and Jio carried the quarter.",
    }
    return {**row, **overrides}


# --------------------------------------------------------------------------
# is_official
# --------------------------------------------------------------------------


def test_official_domains_are_recognised():
    assert n.is_official("https://www.nseindia.com/corporate/announcement") is True
    assert n.is_official("https://archives.bseindia.com/xml-data/x.pdf") is True


def test_a_news_site_is_not_official():
    assert n.is_official("https://example.com/reliance-q1") is False
    # the check is on the host, not a substring: a path must not fool it
    assert n.is_official("https://blog.example.com/why-nseindia.com-is-wrong") is False


# --------------------------------------------------------------------------
# parse_pub_date
# --------------------------------------------------------------------------


def test_naive_provider_dates_are_read_as_utc():
    got = n.parse_pub_date("2026-08-17 09:12:33")
    assert got == datetime(2026, 8, 17, 9, 12, 33, tzinfo=UTC)
    assert got.tzinfo is not None, "a naive datetime cannot be freshness-classified"


def test_offset_dates_are_preserved():
    assert n.parse_pub_date("2026-08-17T09:12:33Z") == datetime(2026, 8, 17, 9, 12, 33, tzinfo=UTC)


def test_an_undateable_article_is_none_not_now():
    # the whole point: a fabricated timestamp makes an old story look fresh
    assert n.parse_pub_date("last Tuesday") is None
    assert n.parse_pub_date("") is None
    assert n.parse_pub_date(None) is None


# --------------------------------------------------------------------------
# parse_newsdata
# --------------------------------------------------------------------------


def test_a_well_formed_row_becomes_a_news_item():
    (item,) = n.parse_newsdata(payload(article()))
    assert item.headline == "Reliance Q1 profit rises 8% on retail strength"
    assert item.url == "https://example.com/reliance-q1"
    assert item.source == "example"
    assert item.description == "Retail and Jio carried the quarter."
    assert item.is_official is False


def test_rows_missing_a_link_headline_or_date_are_dropped():
    out = n.parse_newsdata(
        payload(
            article(link=None),
            article(title=None),
            article(pubDate="whenever"),
            article(link="https://example.com/kept"),
        )
    )
    assert [i.url for i in out] == ["https://example.com/kept"]


def test_a_blank_description_is_stored_as_none():
    (item,) = n.parse_newsdata(payload(article(description="   ")))
    assert item.description is None


def test_an_empty_or_broken_payload_is_empty_not_an_error():
    assert n.parse_newsdata({}) == []
    assert n.parse_newsdata({"results": None}) == []
    assert n.parse_newsdata({"results": ["not a dict"]}) == []


def test_official_source_is_flagged_from_the_url():
    (item,) = n.parse_newsdata(payload(article(link="https://nseindia.com/ann/123")))
    assert item.is_official is True


# --------------------------------------------------------------------------
# within_window
# --------------------------------------------------------------------------


def test_window_drops_older_articles_and_sorts_newest_first():
    old = article(link="https://example.com/old", pubDate="2026-07-01 09:00:00")
    mid = article(link="https://example.com/mid", pubDate="2026-08-15 09:00:00")
    new = article(link="https://example.com/new", pubDate="2026-08-17 09:00:00")
    got = n.within_window(n.parse_newsdata(payload(old, new, mid)), days=7, now=NOW)
    assert [i.url for i in got] == ["https://example.com/new", "https://example.com/mid"]


def test_window_boundary_is_inclusive():
    exactly = (NOW - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    got = n.within_window(n.parse_newsdata(payload(article(pubDate=exactly))), days=7, now=NOW)
    assert len(got) == 1


# --------------------------------------------------------------------------
# OfflineNewsSource — a real adapter, not a mock
# --------------------------------------------------------------------------


def test_offline_source_reads_a_directory_of_payloads(tmp_path):
    (tmp_path / "day1.json").write_text(json.dumps(payload(article())), encoding="utf-8")
    (tmp_path / "day2.json").write_text(
        json.dumps(
            payload(article(title="Reliance opens new refinery", link="https://example.com/two"))
        ),
        encoding="utf-8",
    )
    got = n.OfflineNewsSource(tmp_path).search("Reliance", days=365 * 100)
    assert {i.url for i in got} == {"https://example.com/reliance-q1", "https://example.com/two"}


def test_offline_source_filters_on_the_query_terms(tmp_path):
    (tmp_path / "d.json").write_text(
        json.dumps(payload(article(title="Infosys wins a deal", link="https://example.com/infy"))),
        encoding="utf-8",
    )
    assert n.OfflineNewsSource(tmp_path).search("Reliance", days=365 * 100) == []


def test_offline_source_with_no_directory_is_empty_not_an_error(tmp_path):
    assert n.OfflineNewsSource(tmp_path / "nope").search("Reliance") == []


def test_offline_source_survives_an_unparseable_file(tmp_path):
    (tmp_path / "broken.json").write_text("{ not json", encoding="utf-8")
    (tmp_path / "ok.json").write_text(json.dumps(payload(article())), encoding="utf-8")
    assert len(n.OfflineNewsSource(tmp_path).search("Reliance", days=365 * 100)) == 1


# --------------------------------------------------------------------------
# NewsDataSource quota signalling
# --------------------------------------------------------------------------


def test_http_429_sets_quota_exhausted(monkeypatch):
    """A 429 is a distinguishable failure (daily quota), not a content gap.

    The universe drain relies on this: when it sees the flag it stops and leaves
    the current symbol un-marked, so the next day's cron retries it instead of
    writing the coverage off as 'no news for this ticker'.
    """

    def boom(*_args, **_kwargs):
        resp = n.requests.Response()
        resp.status_code = 429
        raise n.requests.HTTPError("429 Too Many Requests", response=resp)

    monkeypatch.setattr(n.requests, "get", boom)
    src = n.NewsDataSource("key")
    assert src.search("Reliance") == []
    assert src.quota_exhausted is True


def test_an_ordinary_failure_is_not_quota_exhaustion(monkeypatch):
    def boom(*_args, **_kwargs):
        raise n.requests.ConnectionError("no route")

    monkeypatch.setattr(n.requests, "get", boom)
    src = n.NewsDataSource("key")
    assert src.search("Reliance") == []
    assert src.quota_exhausted is False
