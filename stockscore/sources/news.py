"""News adapters — seam S1 again, for the one source that is not yfinance.

Build-plan Step 3 exists before Step 4 for a reason worth stating: the news
corpus is the only thing in this system that **compounds**. Prices can be
backfilled five years at any time; a headline you did not store on the day it
was published is gone. So the ingest path lands before anything that reads it,
and it starts appending immediately.

Two implementations behind one Protocol:

* `NewsDataSource`  — live NewsData.io. Free tier gives headline + description
  only, which is all sentiment needs (doc 2 §05).
* `OfflineNewsSource` — reads `data/news/*.json` off disk. The test double, and
  the way to develop the whole reasoning plane on a plane with no wifi.

The parsing is deliberately separate from the fetching (`parse_newsdata`), so
the interesting half — a provider that returns a row with no link, or a date it
cannot parse — is unit-testable with no network and no key.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import requests

from stockscore.evidence import NewsItem

#: Domains whose statements are the company's or the exchange's own words.
#: `is_official` matters downstream: doc 1 §07 weights a filing above a blog,
#: and the sentiment agent is told which is which rather than guessing.
OFFICIAL_DOMAINS: frozenset[str] = frozenset(
    {"nseindia.com", "bseindia.com", "sebi.gov.in", "rbi.org.in"}
)

NEWSDATA_URL = "https://newsdata.io/api/1/latest"


@runtime_checkable
class NewsSource(Protocol):
    name: str

    def search(self, query: str, *, days: int = 7) -> list[NewsItem]:
        """Recent articles matching `query`.

        Same contract as `MarketSource.fetch`: never raise for a partial or
        empty result. An empty list degrades the news dimension to MISSING,
        which the report renders honestly.
        """
        ...


# --------------------------------------------------------------------------
# parsing — pure, and where every provider quirk is handled
# --------------------------------------------------------------------------


def is_official(url: str) -> bool:
    """True if `url` is an exchange/regulator domain (or a subdomain of one)."""
    host = url.partition("://")[2].partition("/")[0].lower().removeprefix("www.")
    return any(host == d or host.endswith(f".{d}") for d in OFFICIAL_DOMAINS)


def parse_pub_date(raw: Any) -> datetime | None:
    """NewsData's `pubDate` ("2026-08-17 09:12:33", UTC) -> aware datetime.

    Returns None rather than guessing. An article we cannot date cannot be
    freshness-classified, and a fabricated timestamp would make a six-month-old
    story look like today's news — the exact failure doc 5 §02 is written
    against.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


def _text_or_none(raw: Any) -> str | None:
    """A blank description and a missing one are the same fact; store one shape."""
    text = str(raw).strip() if raw is not None else ""
    return text or None


def parse_newsdata(payload: dict[str, Any]) -> list[NewsItem]:
    """One NewsData.io response -> NewsItems. Unusable rows are dropped.

    "Unusable" is narrow and deliberate: no link, no headline, or no parseable
    date. Everything else — a missing description, an unknown source — is fine,
    because `NewsItem` does not require them.
    """
    items: list[NewsItem] = []
    for row in payload.get("results") or []:
        if not isinstance(row, dict):
            continue
        url, headline = row.get("link"), row.get("title")
        published_at = parse_pub_date(row.get("pubDate"))
        if not url or not headline or published_at is None:
            continue
        items.append(
            NewsItem(
                headline=str(headline).strip(),
                url=str(url),
                published_at=published_at,
                source=str(row.get("source_id") or row.get("source_name") or "unknown"),
                description=_text_or_none(row.get("description")),
                is_official=is_official(str(url)),
            )
        )
    return items


def within_window(
    items: list[NewsItem], days: int, *, now: datetime | None = None
) -> list[NewsItem]:
    """Newest first, and only what falls inside `days`.

    The provider's own window is unreliable on the free tier, so the window is
    enforced here as well — the read path and the ingest path then agree about
    what "last 30 days" means.
    """
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days)
    return sorted(
        (i for i in items if i.published_at >= cutoff),
        key=lambda i: i.published_at,
        reverse=True,
    )


# --------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------


class NewsDataSource:
    """Live NewsData.io. Implements `NewsSource` structurally."""

    name = "newsdata"

    def __init__(self, api_key: str, *, country: str = "in", category: str = "business") -> None:
        if not api_key:
            raise ValueError("NewsDataSource needs an API key (NEWSDATA_API_KEY)")
        self._api_key = api_key
        self._country = country
        self._category = category
        self.quota_exhausted = False

    def search(self, query: str, *, days: int = 7) -> list[NewsItem]:
        params = {
            "apikey": self._api_key,
            "q": query,
            "country": self._country,
            "category": self._category,
            "language": "en",
        }
        try:
            response = requests.get(NEWSDATA_URL, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 429:
                # A quota failure is a real, distinguishable problem, not a
                # content gap. The universe drain stops and leaves the symbol
                # un-marked so it is retried on the next day's cron.
                self.quota_exhausted = True
            return []
        except Exception:
            # doc 2 C2: a dead provider degrades one dimension. The caller
            # (the cron) reports "0 new"; the report says "no data".
            return []
        return within_window(parse_newsdata(payload), days)


class OfflineNewsSource:
    """Reads `*.json` files shaped like a NewsData response off disk.

    Not a mock bolted onto the tests — a real adapter. It is how the reasoning
    plane is developed and tested without a key, and it is what makes the news
    half of this pipeline reproducible: the same files always yield the same
    articles.
    """

    name = "offline"

    def __init__(self, directory: Path) -> None:
        self._dir = directory

    def search(self, query: str, *, days: int = 7) -> list[NewsItem]:
        if not self._dir.is_dir():
            return []
        items: list[NewsItem] = []
        for path in sorted(self._dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            items.extend(parse_newsdata(payload))
        # the file corpus is not query-scoped, so filter here on the terms the
        # live provider would have matched server-side
        terms = [t.lower() for t in query.split() if len(t) > 2]
        matched = [
            i
            for i in items
            if not terms or any(t in f"{i.headline} {i.url}".lower() for t in terms)
        ]
        return within_window(matched, days)
