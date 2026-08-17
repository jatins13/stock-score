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

    The subtlety worth knowing: **an unset key does not mean no credentials.**
    The Anthropic SDK also resolves `ANTHROPIC_AUTH_TOKEN` and an `ant auth
    login` OAuth profile from `~/.config/anthropic/`, so a bare `Anthropic()`
    can be perfectly authenticated with `ANTHROPIC_API_KEY` empty. Routing
    straight to offline on a falsy setting would silently disable the reasoning
    plane for that user, then print a note claiming no key is configured.

    So the check is made by the SDK, not by us: build the client, let it resolve
    whatever it can, and ask it what it found. The SDK does not raise on missing
    credentials at construction — it raises on the first request — so without
    this probe an unauthenticated run would make one doomed call per phase and
    report three transport errors instead of one honest "offline".
    """
    cfg = cfg or settings()
    from stockscore.reason.base import AnthropicReasoner, OfflineReasoner

    if cfg.reason_source != "anthropic":
        return OfflineReasoner(f"reason_source={cfg.reason_source}")

    try:
        import anthropic

        client = (
            anthropic.Anthropic(api_key=cfg.anthropic_api_key)
            if cfg.anthropic_api_key
            else anthropic.Anthropic()
        )
    except Exception as exc:  # SDK missing, or a malformed profile on disk
        return OfflineReasoner(f"{type(exc).__name__}: {exc}")

    if not (client.api_key or client.auth_token or client.credentials):
        return OfflineReasoner(
            "no credentials — set ANTHROPIC_API_KEY in .env or run `ant auth login`"
        )

    return AnthropicReasoner(
        client=client,
        cheap_model=cfg.llm_cheap_model,
        strong_model=cfg.llm_strong_model,
    )
