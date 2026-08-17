"""The reasoning plane — every module here touches an LLM, and only these do.

The rule that makes the rest of the system trustworthy: **nothing in this
package produces a number that is not already in the EvidenceStore.** These
modules transcribe (`results`), classify (`news`), and arrange (`synthesis`).
The arithmetic lives in `compute/` and `scoring.py`, where it can be tested.
"""

from stockscore.config import Settings, settings
from stockscore.reason.base import Reasoner


def make_reasoner(cfg: Settings | None = None) -> Reasoner:
    """The configured provider — "anthropic" (default) or "offline".

    A missing key is NOT fatal, unlike a missing market feed: three of nine
    dimensions come from the reasoning plane, and a numbers-only report is
    exactly what week 1 shipped. So this falls back to `OfflineReasoner`, which
    refuses to invent anything and says so in the report.
    """
    cfg = cfg or settings()
    if cfg.reason_source == "anthropic" and cfg.anthropic_api_key:
        from stockscore.reason.base import AnthropicReasoner

        return AnthropicReasoner(
            cfg.anthropic_api_key,
            cheap_model=cfg.llm_cheap_model,
            strong_model=cfg.llm_strong_model,
        )
    from stockscore.reason.base import OfflineReasoner

    if cfg.reason_source != "anthropic":
        return OfflineReasoner(f"reason_source={cfg.reason_source}")
    return OfflineReasoner()
