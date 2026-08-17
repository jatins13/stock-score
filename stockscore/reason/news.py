"""News sentiment — stored articles in, one labelled summary out (Step 4).

Reads the corpus the Step 3 cron has been appending. Never fetches: the read
path and the write path are separate on purpose, so a report is never hostage to
a news API being up (doc 2 §07).

The design decision worth naming: the model labels **each article by url** as
well as producing an overall score. A bare -0.4 is unattributable — you cannot
tell whether it came from one alarming headline or twenty mildly negative ones.
Per-article labels make the number auditable in the same way `Datum.prov` makes
a price auditable, and the report can show the receipts.

Official statements (`is_official`) are marked in the prompt rather than
silently weighted. Doc 1 §07 ranks a filing above a blog, and telling the model
which is which beats hoping it infers it from a domain name.
"""

from pydantic import BaseModel, Field

from stockscore.evidence import ArticleSentiment, NewsItem, NewsSummary, Provenance
from stockscore.reason.base import Reasoner, Tier

#: Sentiment needs headline + snippet, not a corpus. Keeps the cheap call cheap
#: and stops one verbose article from crowding out nineteen others.
MAX_ARTICLES = 30
SNIPPET_CHARS = 300

SYSTEM = """\
You label financial news about one listed company for sentiment.

Rules:
1. Judge sentiment as it bears on the company's business and share price, not
   on whether the news is pleasant. A large capex announcement is not
   "positive" by default; a fine is not "negative" if it was already known and
   trivially small.
2. Label every article you are given, keyed by its exact url. Do not invent
   articles, and do not label one you were not given.
3. `score` is the overall balance, -1 (clearly bearish) to +1 (clearly
   bullish), 0 for genuinely mixed or immaterial coverage. Weight articles
   marked OFFICIAL above ordinary press coverage.
4. `themes` is 2-5 short noun phrases naming what the coverage is actually
   about ("refining margins", "retail expansion") — not sentiment words.
5. `summary` is two sentences at most. Describe what was reported. Do not
   forecast, do not recommend, and do not state any figure that does not appear
   in the headlines and snippets you were given.
"""


class Sentiment(BaseModel):
    """The wire contract — `NewsSummary` minus the provenance we stamp ourselves.

    Provenance is ours to assert, not the model's. Asking it for an `as_of`
    would let a hallucinated date drive the freshness badge, which is the one
    thing doc 5 §02 cannot tolerate.
    """

    score: float
    themes: list[str] = Field(default_factory=list)
    labels: list[ArticleSentiment] = Field(default_factory=list)
    summary: str = ""


def _render(items: list[NewsItem]) -> str:
    lines: list[str] = []
    for item in items:
        tag = " [OFFICIAL]" if item.is_official else ""
        snippet = (item.description or "")[:SNIPPET_CHARS]
        lines.append(
            f"- url: {item.url}\n"
            f"  date: {item.published_at.date()}{tag}\n"
            f"  headline: {item.headline}\n"
            f"  snippet: {snippet}"
        )
    return "\n".join(lines)


def summarise(reasoner: Reasoner, symbol: str, items: list[NewsItem]) -> NewsSummary | None:
    """Label a window of stored articles. None if there is nothing to read.

    `prov.as_of` is the newest article's date, not today: a sentiment read on
    Monday over Friday's coverage is a Friday number, and the freshness badge
    has to be able to say so (doc 5 §02).
    """
    if not items:
        return None

    window = items[:MAX_ARTICLES]
    result = reasoner.structured(
        system=SYSTEM,
        prompt=(
            f"Company: {symbol}\n"
            f"Articles ({len(window)}, newest first):\n\n{_render(window)}\n\n"
            "Label each article by its url and give the overall balance."
        ),
        schema=Sentiment,
        tier=Tier.CHEAP,
    )
    if result is None:
        return None

    # Drop labels for urls we did not send. The model is not supposed to invent
    # articles, and this is the boundary that makes "supposed to" enforceable.
    known = {item.url for item in window}
    labels = [label for label in result.labels if label.url in known]
    dropped = len(result.labels) - len(labels)
    if dropped:
        reasoner.errors.append(f"news: dropped {dropped} sentiment label(s) for unknown urls")

    return NewsSummary(
        score=result.score,
        themes=result.themes,
        labels=labels,
        summary=result.summary,
        prov=Provenance(
            source=f"llm:{reasoner.name}",
            as_of=window[0].published_at.date(),
        ),
    )
