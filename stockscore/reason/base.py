"""The Reasoner contract — the reasoning plane's one seam.

Same shape as `sources/base.py`, and for the same reason: the pipeline never
learns which provider it is talking to, so swapping models is configuration and
not a rewrite (doc 3 §06).

Three rules this file encodes, all of them from doc 1 §01 and doc 2 C7/C8:

1.  **Every LLM call returns a validated pydantic model or None.** There is no
    "parse the JSON and hope" path, because a malformed or half-hallucinated
    response has to fail at the boundary rather than downstream in the report.
2.  **A failure is None, never an exception.** One dead dimension degrades the
    run (doc 2 C2). The reason goes in `errors`, exactly like `MarketSnapshot`.
3.  **Two models, cheap and strong** (doc 2 C8). Extraction and sentiment are
    mechanical; only the final narrative needs real reasoning. That split is
    the entire cost-control strategy, so it is a parameter on every call.

Python note (vs Java): `TypeVar` bound to `BaseModel` plus `type[T]` in the
signature is the equivalent of `<T extends Contract> T call(Class<T>)` — the
caller passes the class and gets that type back, checked statically.
"""

from enum import StrEnum
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class Tier(StrEnum):
    """Which of the two models to spend (doc 2 C8)."""

    CHEAP = "cheap"  # transcription, classification, sentiment
    STRONG = "strong"  # the one narrative that needs real reasoning


@runtime_checkable
class Reasoner(Protocol):
    name: str
    #: Non-fatal degradations, appended to rather than raised. The analyzer
    #: drains this into `EvidenceStore.degraded` after each phase.
    errors: list[str]

    def structured(
        self, *, system: str, prompt: str, schema: type[T], tier: Tier = Tier.CHEAP
    ) -> T | None:
        """Ask for exactly `schema` back, or None.

        Contract: never raises. A transport error, a refusal, a validation
        failure and a missing key all come back as None with a note in
        `errors`, because a report with no news sentiment is fine and a crashed
        run is not.
        """
        ...


class AnthropicReasoner:
    """The live provider. Implements `Reasoner` structurally.

    Uses `messages.parse()` rather than hand-rolled JSON prompting: the schema
    is enforced by the API and the SDK hands back a validated instance, so C7's
    "fails loudly at the boundary" is the default rather than something we
    remember to do.
    """

    name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        cheap_model: str,
        strong_model: str,
        max_tokens: int = 16_000,
        client: Any | None = None,
    ) -> None:
        # `client` may be injected (tests pass a fake), exactly like
        # `KiteMarketSource` — the established shape for this in the codebase.
        if client is None:
            # Imported lazily so the data plane runs with the SDK uninstalled —
            # the whole point of week 1 being LLM-free.
            import anthropic

            # `api_key=None` is not "no credentials": the SDK then resolves
            # ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth login`
            # profile on disk, in that order. Passing None through lets an
            # OAuth-profile user work, and the SDK raises here if there really
            # is nothing — which `make_reasoner` turns into the offline
            # fallback with the SDK's own message attached.
            client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self._client = client
        self._models = {Tier.CHEAP: cheap_model, Tier.STRONG: strong_model}
        self._max_tokens = max_tokens
        self.errors: list[str] = []

    def structured(
        self, *, system: str, prompt: str, schema: type[T], tier: Tier = Tier.CHEAP
    ) -> T | None:
        model = self._models[tier]
        try:
            response = self._client.messages.parse(
                model=model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
            )
        except Exception as exc:
            self.errors.append(f"{schema.__name__} via {model}: {type(exc).__name__}: {exc}")
            return None

        # Check stop_reason BEFORE reading content: a safety refusal is a
        # successful HTTP 200 with nothing usable in it, and a truncated
        # response is a half-object that must not be treated as a whole one.
        if response.stop_reason == "refusal":
            self.errors.append(f"{schema.__name__} via {model}: model declined the request")
            return None
        if response.stop_reason == "max_tokens":
            self.errors.append(f"{schema.__name__} via {model}: output truncated at max_tokens")
            return None
        return response.parsed_output


class OfflineReasoner:
    """No key, no reasoning — and deliberately no substitute for it.

    The tempting thing here is a stub that returns plausible-looking sentiment
    so the pipeline "works" offline. That would be the exact failure mode this
    whole architecture exists to prevent: a fabricated number nobody labelled as
    fabricated. So this returns None for everything and says why, the dimension
    renders as explicit no-data, and confidence drops accordingly — which is the
    honest description of a system with no model attached.

    Tests that need canned LLM output construct the pydantic contracts directly;
    that is a test double's job, not a production adapter's.
    """

    name = "offline"

    def __init__(self, note: str = "no ANTHROPIC_API_KEY configured") -> None:
        self._note = note
        self.errors: list[str] = []

    def structured(
        self, *, system: str, prompt: str, schema: type[T], tier: Tier = Tier.CHEAP
    ) -> T | None:
        return None

    @property
    def note(self) -> str:
        return f"reasoning plane offline: {self._note}"
