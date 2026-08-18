"""The reasoning plane — every module here touches an LLM, and only these do.

The rule that makes the rest of the system trustworthy: **nothing in this
package produces a number that is not already in the EvidenceStore.** These
modules transcribe (`results`), classify (`news`), and arrange (`synthesis`).
The arithmetic lives in `compute/` and `scoring.py`, where it can be tested.
"""

import os

from stockscore.config import Settings, settings
from stockscore.reason.base import Reasoner


def make_reasoner(cfg: Settings | None = None) -> Reasoner:
    """The configured provider — "anthropic", "claude_cli", "gemini", "groq"
    or "offline".

    A missing key is NOT fatal, unlike a missing market feed: three of nine
    dimensions come from the reasoning plane, and a numbers-only report is
    exactly what week 1 shipped. So this falls back to `OfflineReasoner`, which
    refuses to invent anything and says so in the report.

    The subtlety worth knowing: **an unset key does not mean no credentials.**
    The Anthropic SDK also resolves `ANTHROPIC_AUTH_TOKEN` and an `ant auth
    login` OAuth profile from `~/.config/anthropic/`, and the Gemini SDK reads
    `GOOGLE_API_KEY` and `GEMINI_API_KEY` from the environment, so a bare
    constructor call can be perfectly authenticated with the dedicated env var
    empty. Routing straight to offline on a falsy setting would silently
    disable the reasoning plane for that user, then print a note claiming no
    key is configured.

    So the check is made by the SDK, not by us, and each SDK dictates the
    shape of the probe: Anthropic's client resolves credentials lazily, so we
    build it and ask what it found; Gemini's client raises `ValueError` at
    construction when it can resolve no key, so there the try/except IS the
    check and the note carries the SDK's own message.
    """
    cfg = cfg or settings()
    from stockscore.reason.base import (
        AnthropicReasoner,
        ClaudeCliReasoner,
        GeminiReasoner,
        GroqReasoner,
        OfflineReasoner,
    )

    if cfg.reason_source == "claude_cli":
        # The OAuth path for a user signed into Claude Code but without an API
        # key: Claude Code keeps its session in the OS keychain, which the SDK
        # cannot read, so the CLI bridge reuses the login the user already has.
        return ClaudeCliReasoner(
            cheap_model=cfg.llm_cheap_model,
            strong_model=cfg.llm_strong_model,
        )

    if cfg.reason_source == "groq":
        # The free-tier path: open-weights models, no credit card, rate-limited
        # rather than paid. Groq has no OAuth profile for an SDK to resolve, so
        # — alone among the providers — a falsy key really does mean no
        # credentials, and the factory probes it directly instead of deferring
        # to a library. GROQ_API_KEY in the environment counts too, matching
        # the SDK adapters' "an unset setting is not no credentials" rule.
        api_key = cfg.groq_api_key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            return OfflineReasoner("no GROQ_API_KEY configured")
        return GroqReasoner(
            api_key=api_key,
            cheap_model=cfg.groq_cheap_model,
            strong_model=cfg.groq_strong_model,
        )

    if cfg.reason_source == "gemini":
        # Gemini needs no credential probe of our own: unlike the Anthropic
        # client, this one raises ValueError at CONSTRUCTION when it can
        # resolve no key, so the try/except is already the honest check and the
        # message is the SDK's own. Do not re-implement its env-var resolution
        # here — it reads both GOOGLE_API_KEY and GEMINI_API_KEY, and a
        # hand-written guard listing one of them silently sends a perfectly
        # authenticated user offline.
        try:
            import google.genai as genai

            client = (
                genai.Client(api_key=cfg.gemini_api_key) if cfg.gemini_api_key else genai.Client()
            )
        except Exception as exc:  # SDK missing, or no key it can resolve
            return OfflineReasoner(f"{type(exc).__name__}: {exc}")
        return GeminiReasoner(
            client=client,
            cheap_model=cfg.gemini_cheap_model,
            strong_model=cfg.gemini_strong_model,
        )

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
