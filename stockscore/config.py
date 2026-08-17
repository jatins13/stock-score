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

    scoring_yaml: Path = DEFAULT_SCORING_YAML
    report_dir: Path = PROJECT_ROOT / "out"
    filings_dir: Path = PROJECT_ROOT / "data" / "filings"

    #: How much price history to pull. 5y because the report's chart and the
    #: (later) own-median valuation anchor both need it.
    history_period: str = "5y"

    #: Hand-curated peer lists beat fighting a sector classifier (doc 2 §05).
    peer_lists: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "RELIANCE.NS": ["ONGC.NS", "IOC.NS", "BPCL.NS", "GAIL.NS"],
            "TCS.NS": ["INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS"],
            "HDFCBANK.NS": ["ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS"],
        }
    )

    def peers_for(self, symbol: str) -> list[str]:
        return self.peer_lists.get(symbol.upper(), [])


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
    staleness_decay: float = 0.5
    overrides: dict[str, Override] = Field(default_factory=dict)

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
