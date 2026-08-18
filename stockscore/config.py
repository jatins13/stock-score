"""Settings + the scoring.yaml loader (doc 5 §03).

Two kinds of config, deliberately separated:

* `Settings`  — environment/secrets. Changes per machine. From env or .env.
* `Profile`   — scoring opinion. Changes per experiment. From scoring.yaml,
                validated on load so a bad config fails loudly at startup
                rather than silently mis-scoring.

Python note (vs Java): `BaseSettings` is `@ConfigurationProperties` — field
names map to env vars (`DB_URL` -> `db_url`) with types coerced and validated.
`@field_validator` is your `@AssertTrue`, but it runs at construction and the
object is never observable in an invalid state.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCORING_YAML = PROJECT_ROOT / "scoring.yaml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # matches docker-compose.yml (host port 5433 to avoid clashing with a
    # local Postgres you may already run professionally)
    db_url: str = "postgresql://stockscore:stockscore@localhost:5433/stockscore"

    #: Which market feed to use: "yfinance" (default, no auth) or "kite"
    #: (official, needs kite_api_key + kite_access_token from Kite Connect).
    market_source: str = "yfinance"
    kite_api_key: str | None = None
    kite_access_token: str | None = None

    #: News feed: "newsdata" (live, needs newsdata_api_key) or "offline"
    #: (reads news_dir/*.json — the no-key path, see sources/news.py).
    news_source: str = "newsdata"
    newsdata_api_key: str | None = None
    #: How far back the report's news section looks. Matches scoring.yaml's
    #: `freshness_days.news` so the window and the staleness badge agree.
    news_window_days: int = 30

    #: Reasoning plane: "anthropic", "claude_cli", "gemini", "groq" (live) or
    #: "offline" (deterministic stub). Same shape as market_source/news_source —
    #: the pipeline never learns which provider it is talking to (doc 3 §06).
    reason_source: str = "anthropic"
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    #: doc 2 C8 — cheap model extracts, strong model synthesises. This is the
    #: entire cost-control strategy, so it is two settings per provider, not
    #: one. Model IDs are provider-specific (claude-* vs gemini-*), so each
    #: provider names its own rather than the factory guessing.
    llm_cheap_model: str = "claude-haiku-4-5"
    llm_strong_model: str = "claude-opus-5"
    gemini_cheap_model: str = "gemini-3.6-flash"
    #: Default is a flash model because gemini-3.1-pro-preview is paid-only
    #: (free tier quota is 0). On a paid key, set GEMINI_STRONG_MODEL=gemini-3.1-pro-preview
    #: to buy back the cheap/strong split that doc 2 C8 wants.
    gemini_strong_model: str = "gemini-3.6-flash"
    #: Groq free-tier model IDs, verified against this account's catalog.
    #: The strong model is gpt-oss-120b — the best reasoner Groq gives away,
    #: and one of the two that supports strict structured outputs. The cheap
    #: model is compound-mini, a plain instruct model with no chain-of-thought,
    #: so the mechanical tiers (extraction, sentiment) burn no reasoning tokens
    #: against the free tier's TPM budget. doc 2 C8's split survives intact.
    groq_cheap_model: str = "groq/compound-mini"
    groq_strong_model: str = "openai/gpt-oss-120b"

    scoring_yaml: Path = DEFAULT_SCORING_YAML
    report_dir: Path = PROJECT_ROOT / "out"
    filings_dir: Path = PROJECT_ROOT / "data" / "filings"
    news_dir: Path = PROJECT_ROOT / "data" / "news"

    #: How much price history to pull. 5y because the report's chart and the
    #: (later) own-median valuation anchor both need it.
    history_period: str = "5y"

    #: Hand-curated peer lists beat fighting a sector classifier (doc 2 §05).
    peer_lists: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "RELIANCE.NS": ["ONGC.NS", "IOC.NS", "BPCL.NS", "GAIL.NS"],
            "TCS.NS": ["INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS"],
            "HDFCBANK.NS": ["ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS"],
            "BEL.NS": ["HAL.NS", "BDL.NS", "MAZDOCK.NS", "COCHINSHIP.NS"],
        }
    )

    #: Search terms for the news cron. Same reasoning as `peer_lists`: a short
    #: hand-curated map beats fighting an entity resolver, and "RELIANCE.NS" is
    #: not a phrase any journalist writes.
    news_queries: dict[str, str] = Field(
        default_factory=lambda: {
            "RELIANCE.NS": "Reliance Industries",
            "TCS.NS": "Tata Consultancy Services",
            "HDFCBANK.NS": "HDFC Bank",
            "BEL.NS": "Bharat Electronics",
        }
    )

    def peers_for(self, symbol: str) -> list[str]:
        return self.peer_lists.get(symbol.upper(), [])

    def news_query_for(self, symbol: str) -> str:
        """Falls back to the bare symbol stem so an unlisted ticker still
        searches for something plausible rather than nothing at all."""
        return self.news_queries.get(symbol.upper()) or symbol.partition(".")[0].title()


class Override(BaseModel):
    """Red-flag rule (doc 5 §04). Parsed now, applied in Step 5."""

    trigger_delta_pp: float
    action: Literal["cap", "penalty"]
    ceiling: int | None = None
    points: float | None = None


class Profile(BaseModel):
    """One asset class's scoring opinion. doc 5 §03."""

    weights: dict[str, float]
    freshness_days: dict[str, int]
    #: metric -> [worst, best]. See scoring.yaml; the direction lives in the
    #: numbers, so a lower-is-better metric is simply a descending pair.
    anchors: dict[str, list[float]] = Field(default_factory=dict)
    staleness_decay: float = 0.5
    overrides: dict[str, Override] = Field(default_factory=dict)

    @field_validator("anchors")
    @classmethod
    def _pairs(cls, anchors: dict[str, list[float]]) -> dict[str, list[float]]:
        for name, pair in anchors.items():
            if len(pair) != 2:
                raise ValueError(f"anchor {name!r} must be [worst, best], got {pair}")
            if pair[0] == pair[1]:
                raise ValueError(f"anchor {name!r} has worst == best, which scores nothing")
        return anchors

    def anchor(self, metric: str) -> tuple[float, float] | None:
        pair = self.anchors.get(metric)
        return (pair[0], pair[1]) if pair else None

    @field_validator("weights")
    @classmethod
    def _sum_to_100(cls, w: dict[str, float]) -> dict[str, float]:
        total = sum(w.values())
        if abs(total - 100) > 0.01:
            raise ValueError(f"weights must sum to 100, got {total}")
        return w

    def max_age(self, dimension: str, default: int = 30) -> int:
        return self.freshness_days.get(dimension, default)


def load_profiles(path: Path | None = None) -> dict[str, Profile]:
    raw: dict[str, Any] = yaml.safe_load((path or DEFAULT_SCORING_YAML).read_text())
    return {name: Profile.model_validate(body) for name, body in raw["profiles"].items()}


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def profiles() -> dict[str, Profile]:
    return load_profiles(settings().scoring_yaml)


def profile_for(asset_class: str) -> Profile:
    """EQUITY -> the equity profile. doc 5 §03: the commodity 'reweight' is not
    a code path, it is another row in the same file."""
    return profiles()[asset_class.lower()]
