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

import json
import os
import re
import subprocess
import time
from collections.abc import Callable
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


class GeminiReasoner:
    """The Gemini provider. Implements `Reasoner` structurally.

    Uses the SDK's structured output (`response_schema` + `response_mime_type`)
    the same way `AnthropicReasoner` uses `messages.parse`: the API enforces the
    schema and the SDK hands back a validated instance, so C7's "fails loudly at
    the boundary" is the default rather than something we remember to do.

    `google.genai` is imported lazily so the data plane still runs with the SDK
    uninstalled — the same property that keeps week 1 LLM-free.
    """

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        cheap_model: str,
        strong_model: str,
        max_tokens: int = 8192,
        max_retries: int = 3,
        retry_base: float = 2.0,
        sleep: Callable[[float], None] | None = None,
        client: Any | None = None,
    ) -> None:
        if client is None:
            import google.genai as genai

            # api_key=None is not "no credentials" here either: the SDK also
            # resolves GOOGLE_API_KEY. Passing None through lets an env-var
            # user work without duplicating the key in .env.
            client = genai.Client(api_key=api_key)
        self._client = client
        self._models = {Tier.CHEAP: cheap_model, Tier.STRONG: strong_model}
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._retry_base = retry_base
        self._sleep = sleep or time.sleep
        self.errors: list[str] = []

    def structured(
        self, *, system: str, prompt: str, schema: type[T], tier: Tier = Tier.CHEAP
    ) -> T | None:
        model = self._models[tier]
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "system_instruction": system,
                        "response_mime_type": "application/json",
                        "response_schema": schema,
                        "max_output_tokens": self._max_tokens,
                    },
                )
                break
            except Exception as exc:
                # Free-tier 429/503 spikes are transient: back off and retry.
                # Everything else is a real failure and degrades immediately.
                if attempt < self._max_retries and _is_retryable(exc):
                    self._sleep(self._retry_base * 2**attempt)
                    continue
                self.errors.append(f"{schema.__name__} via {model}: {type(exc).__name__}: {exc}")
                return None

        # candidates is empty when the request was blocked at the gate
        # (prompt_feedback), and `parsed` is None when the content could not be
        # validated against the schema — both are None-with-a-note, never a
        # half-object treated as a whole one.
        if not response.candidates:
            reason = getattr(response.prompt_feedback, "block_reason", None)
            block = f" ({reason})" if reason else ""
            self.errors.append(f"{schema.__name__} via {model}: no candidates returned{block}")
            return None

        finish = response.candidates[0].finish_reason
        if finish.name in {
            "SAFETY",
            "PROHIBITED_CONTENT",
            "BLOCKLIST",
            "RECITATION",
            "IMAGE_SAFETY",
            "IMAGE_PROHIBITED_CONTENT",
        }:
            self.errors.append(f"{schema.__name__} via {model}: blocked ({finish.name})")
            return None
        if finish.name == "MAX_TOKENS":
            self.errors.append(f"{schema.__name__} via {model}: output truncated at max_tokens")
            return None
        return response.parsed


class ClaudeCliReasoner:
    """The `claude` CLI as the provider — the OAuth path for signed-in users.

    `claude auth login` keeps its session in the OS keychain, which the Python
    SDK cannot read (verified against anthropic 0.122.0: no OAuth helper ships
    in `anthropic.lib`, and it resolves only env vars or `~/.config/anthropic/`
    profiles). Rather than scrape the keychain, this adapter asks the same CLI
    the user is already signed into: each call is a `claude -p` invocation that
    authenticates with the stored session and prints the model's reply.

    Structured output is `schema.model_validate(_extract_json(reply))` — the
    schema is enforced at the boundary here too (C7), just a little later than
    the SDK adapters, because a CLI has no `messages.parse()`. The schema is
    also *shown* to the model (the SDK passes it to the API; a CLI only knows
    what the prompt says), which is what makes a cheap model actually comply.
    A non-JSON or schema-invalid reply is None-with-a-note, exactly like the
    other adapters.
    """

    name = "claude_cli"

    def __init__(
        self,
        *,
        command: str = "claude",
        cheap_model: str = "claude-haiku-4-5",
        strong_model: str = "claude-opus-5",
        timeout: float = 360.0,
        run: Callable[..., str] | None = None,
    ) -> None:
        self._command = command
        self._models = {Tier.CHEAP: cheap_model, Tier.STRONG: strong_model}
        self._timeout = timeout
        self._run = run or _run_cli
        self.errors: list[str] = []

    def structured(
        self, *, system: str, prompt: str, schema: type[T], tier: Tier = Tier.CHEAP
    ) -> T | None:
        model = self._models[tier]
        schema_hint = json.dumps(schema.model_json_schema())
        try:
            reply = self._run(
                self._command,
                model,
                (
                    f"{system}\n\n{prompt}\n\nOutput a single JSON object matching "
                    f"exactly this schema:\n{schema_hint}"
                ),
                self._timeout,
            )
        except Exception as exc:
            self.errors.append(
                f"{schema.__name__} via {model} (claude cli): {type(exc).__name__}: {exc}"
            )
            return None

        payload = _extract_json(reply)
        if payload is None:
            self.errors.append(f"{schema.__name__} via {model} (claude cli): reply was not JSON")
            return None
        try:
            return schema.model_validate(payload)
        except Exception as exc:
            self.errors.append(
                f"{schema.__name__} via {model} (claude cli): schema validation failed: {exc}"
            )
            return None


class GroqReasoner:
    """The Groq provider — open-weights models on the free tier.

    Groq hosts Llama / GPT-OSS / Qwen at an OpenAI-compatible endpoint
    (`https://api.groq.com/openai/v1`). The free plan needs no credit card:
    it is rate-limited rather than paid (roughly 30 req/min and ~1k req/day
    per model), which is plenty for a per-instrument report — the path when
    a Claude or Gemini subscription is not worth the cost.

    The API is OpenAI-compatible, so this talks to it with `requests` — one
    endpoint, no SDK to keep current. JSON mode (`response_format`) guarantees
    syntactically valid JSON on every model; the pydantic schema is then
    enforced at the boundary with `model_validate_json` / `_extract_json`,
    exactly like `ClaudeCliReasoner` (C7 — the schema is also shown to the
    model, since a chat-completions API only knows what the prompt says).
    """

    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        cheap_model: str = "groq/compound-mini",
        strong_model: str = "openai/gpt-oss-120b",
        base_url: str = "https://api.groq.com/openai/v1/chat/completions",
        max_tokens: int = 8192,
        max_retries: int = 3,
        retry_base: float = 2.0,
        timeout: float = 120.0,
        sleep: Callable[[float], None] | None = None,
        session: Any | None = None,
    ) -> None:
        # `api_key=None` is not "no credentials" here either: the factory and
        # this constructor both fall back to GROQ_API_KEY, so an env-var user
        # needs no duplicate entry in .env. `session` may be injected (tests
        # pass a fake) — the established shape for every adapter in this file.
        self._api_key = api_key or os.environ.get("GROQ_API_KEY")
        self._base_url = base_url
        self._models = {Tier.CHEAP: cheap_model, Tier.STRONG: strong_model}
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._retry_base = retry_base
        self._timeout = timeout
        self._sleep = sleep or time.sleep
        self._session = session
        self.errors: list[str] = []

    def structured(
        self, *, system: str, prompt: str, schema: type[T], tier: Tier = Tier.CHEAP
    ) -> T | None:
        model = self._models[tier]
        schema_hint = json.dumps(schema.model_json_schema())
        payload = {
            "model": model,
            "max_tokens": self._max_tokens,
            "temperature": 0.0,
            # JSON mode is the one structured-output knob every Groq model
            # accepts (strict constrained decoding is gpt-oss only, so it is
            # not something we can rely on). It guarantees *valid* JSON; the
            # schema itself is enforced below by pydantic, not by the API.
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"{system}\n\nOutput a single JSON object matching exactly this "
                        f"schema:\n{schema_hint}"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        for attempt in range(self._max_retries + 1):
            try:
                reply = self._post(payload)
                break
            except Exception as exc:
                # Free-tier 429s and 5xx capacity blips are transient: back off
                # and retry. Everything else degrades immediately.
                if attempt < self._max_retries and _is_groq_retryable(exc):
                    self._sleep(self._retry_base * 2**attempt)
                    continue
                self.errors.append(
                    f"{schema.__name__} via {model} (groq): {type(exc).__name__}: {exc}"
                )
                return None

        try:
            data = reply.json()
        except Exception as exc:
            self.errors.append(f"{schema.__name__} via {model} (groq): reply was not JSON: {exc}")
            return None

        choices = data.get("choices") or []
        if not choices:
            self.errors.append(f"{schema.__name__} via {model} (groq): no choices returned")
            return None
        if choices[0].get("finish_reason") == "length":
            self.errors.append(
                f"{schema.__name__} via {model} (groq): output truncated at max_tokens"
            )
            return None
        content = choices[0].get("message", {}).get("content")
        if not content:
            self.errors.append(f"{schema.__name__} via {model} (groq): empty completion")
            return None

        try:
            return schema.model_validate_json(content)
        except Exception:
            # JSON mode guarantees valid JSON, but "valid JSON" and "matches
            # the schema" are different promises — _extract_json is the
            # tolerant second pass, and a still-invalid reply is None-with-a-
            # note, exactly like every other adapter.
            payload_json = _extract_json(content)
            if payload_json is None:
                self.errors.append(f"{schema.__name__} via {model} (groq): reply was not JSON")
                return None
            try:
                return schema.model_validate(payload_json)
            except Exception as exc:
                self.errors.append(
                    f"{schema.__name__} via {model} (groq): schema validation failed: {exc}"
                )
                return None

    def _post(self, payload: dict[str, Any]) -> Any:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._session is not None:
            response = self._session.post(
                self._base_url, headers=headers, json=payload, timeout=self._timeout
            )
        else:
            import requests

            response = requests.post(
                self._base_url, headers=headers, json=payload, timeout=self._timeout
            )
        response.raise_for_status()
        return response


def _run_cli(command: str, model: str, prompt: str, timeout: float) -> str:
    """One `claude -p` call. Raise on a non-zero exit so `structured` degrades
    the same way it does for a transport error in the SDK adapters."""
    result = subprocess.run(
        [command, "-p", "--output-format", "text", "--model", model, prompt],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[:300]
        raise RuntimeError(f"exit {result.returncode}: {detail}")
    return result.stdout.strip()


def _extract_json(text: str) -> Any:
    """Tolerant JSON extraction: a bare object, or one wrapped in ```json
    fences — models wrap their output often enough that stripping beats
    failing a good answer."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _is_retryable(exc: Exception) -> bool:
    """True for the transient capacity failures the free tier is prone to.

    The SDK raises `ClientError`/`ServerError` carrying a numeric `code` and a
    `status` string. Everything else — auth, validation, transport — is a real
    failure and must degrade immediately, not burn retries.
    """
    try:
        from google.genai import errors
    except ImportError:  # data plane still runs without the SDK installed
        return False
    if isinstance(exc, (errors.ClientError, errors.ServerError)):
        return exc.code in (429, 503) or exc.status in {"RESOURCE_EXHAUSTED", "UNAVAILABLE"}
    return False


def _is_groq_retryable(exc: Exception) -> bool:
    """True for the transient capacity failures the free tier is prone to.

    Groq rate-limits at the organisation level and is famous for 429s, and the
    occasional 5xx is a capacity blip on their LPU pool, not a bad request.
    Connection and read timeouts are the same shape of failure. Everything
    else — auth, validation — is a real failure and must degrade immediately,
    not burn retries.
    """
    try:
        import requests
    except ImportError:  # data plane still runs without the HTTP client
        return False
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError):
        status = getattr(exc.response, "status_code", None)
        # 413 is normally a genuine "your request is too big" — but Groq's free
        # tier intermittently answers 413 to requests that succeed moments
        # later unchanged (observed: identical payloads alternate 413/200), so
        # for this provider it is a capacity blip to back off from, like 429.
        return status in (413, 429, 500, 502, 503, 504)
    return False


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
