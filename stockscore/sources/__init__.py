"""Source adapters — seam S1 (doc 3 §06).

Every external feed sits behind an interface. Swapping yfinance for a licensed
provider is a new implementation, not a rewrite; the engine never learns which
feed it is talking to.

`make_market_source` is the one place the pipeline decides *which* feed, driven
by `Settings.market_source`. The analyzer calls it once at construction; every
fetch goes through whichever adapter it returns.
"""

from stockscore.config import Settings, settings
from stockscore.sources.base import MarketSource


def make_market_source(cfg: Settings | None = None) -> MarketSource:
    """The configured adapter — "yfinance" (default) or "kite".

    Kite needs live credentials; if they are missing this raises loudly rather
    than silently falling back, because a report with no price at all is worse
    than a report that refuses to start and says why.
    """
    cfg = cfg or settings()
    if cfg.market_source == "kite":
        from stockscore.sources.kite import KiteMarketSource

        return KiteMarketSource(api_key=cfg.kite_api_key, access_token=cfg.kite_access_token)
    from stockscore.sources.market import YFinanceMarketSource

    return YFinanceMarketSource()
