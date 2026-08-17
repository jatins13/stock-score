"""Spec for the reasoning plane (`stockscore/reason/`).

No network and no key. Two kinds of double, and the distinction matters:

* `FakeAnthropic` stands in for the SDK client, so `AnthropicReasoner`'s real
  error handling — refusals, truncation, transport failures, validation
  failures — is exercised rather than assumed. This is the same injection point
  `tests/test_kite_source.py` uses for the market feed.
* `StubReasoner` stands in for the whole plane, so `results.py`, `news.py` and
  `synthesis.py` can be tested on their prompts and their post-processing
  without any model at all.
"""

import os
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from stockscore.config import Settings
from stockscore.evidence import ArticleSentiment, Claim, NewsItem, QuarterFacts
from stockscore.reason import make_reasoner, synthesis
from stockscore.reason import news as news_reason
from stockscore.reason import results as results_reason
from stockscore.reason.base import (
    AnthropicReasoner,
    GeminiReasoner,
    OfflineReasoner,
    Reasoner,
    Tier,
)


class Shape(BaseModel):
    value: float
    label: str


# --------------------------------------------------------------------------
# doubles
# --------------------------------------------------------------------------


class _Response:
    def __init__(self, parsed: Any, stop_reason: str = "end_turn") -> None:
        self.parsed_output = parsed
        self.stop_reason = stop_reason


class _Messages:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class FakeAnthropic:
    """The two attributes `AnthropicReasoner` actually touches."""

    def __init__(self, outcome: Any) -> None:
        self.messages = _Messages(outcome)


def reasoner_with(outcome: Any) -> tuple[AnthropicReasoner, FakeAnthropic]:
    client = FakeAnthropic(outcome)
    return (
        AnthropicReasoner(
            client=client, cheap_model="cheap-model-id", strong_model="strong-model-id"
        ),
        client,
    )


class StubReasoner:
    """Returns canned contract instances, in order, per schema.

    Deliberately not a production adapter: an offline stub that invents
    plausible output is the failure mode this architecture exists to prevent, so
    `OfflineReasoner` returns None and the canned-answer double lives here in
    the tests where it belongs.
    """

    name = "stub"

    def __init__(self, answers: dict[type, list[Any]] | None = None) -> None:
        self.answers = {k: list(v) for k, v in (answers or {}).items()}
        self.errors: list[str] = []
        self.prompts: list[tuple[type, Tier, str]] = []

    def structured(self, *, system: str, prompt: str, schema: type, tier: Tier = Tier.CHEAP) -> Any:
        self.prompts.append((schema, tier, prompt))
        queue = self.answers.get(schema)
        return queue.pop(0) if queue else None


def test_the_stub_satisfies_the_protocol():
    # Protocol is structural: no `implements` clause, and this is the check.
    assert isinstance(StubReasoner(), Reasoner)
    assert isinstance(OfflineReasoner(), Reasoner)
    assert isinstance(
        GeminiReasoner(client=FakeGemini(None), cheap_model="c", strong_model="s"), Reasoner
    )


# --------------------------------------------------------------------------
# AnthropicReasoner — the degradation contract
# --------------------------------------------------------------------------


def test_a_valid_response_comes_back_as_the_schema():
    reasoner, _ = reasoner_with(_Response(Shape(value=1.5, label="ok")))
    result = reasoner.structured(system="s", prompt="p", schema=Shape)
    assert result == Shape(value=1.5, label="ok")
    assert reasoner.errors == []


def test_the_tier_selects_the_model():
    reasoner, client = reasoner_with(_Response(Shape(value=1.0, label="x")))
    reasoner.structured(system="s", prompt="p", schema=Shape, tier=Tier.CHEAP)
    reasoner.structured(system="s", prompt="p", schema=Shape, tier=Tier.STRONG)
    assert [call["model"] for call in client.messages.calls] == [
        "cheap-model-id",
        "strong-model-id",
    ]


def test_the_schema_is_sent_to_the_api_not_described_in_the_prompt():
    # doc 2 C7 — valid JSON is the API's job, not a paragraph of pleading
    reasoner, client = reasoner_with(_Response(Shape(value=1.0, label="x")))
    reasoner.structured(system="s", prompt="p", schema=Shape)
    assert client.messages.calls[0]["output_format"] is Shape


def test_a_refusal_is_none_not_a_crash_and_not_empty_content():
    reasoner, _ = reasoner_with(_Response(None, stop_reason="refusal"))
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "declined" in reasoner.errors[0]


def test_a_truncated_response_is_rejected_rather_than_half_used():
    # stop_reason max_tokens means the object is incomplete; a half-narrative
    # would render as a whole one
    reasoner, _ = reasoner_with(_Response(Shape(value=1.0, label="x"), stop_reason="max_tokens"))
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "truncated" in reasoner.errors[0]


def test_a_transport_failure_degrades_the_dimension(monkeypatch):
    reasoner, _ = reasoner_with(ConnectionError("connection reset"))
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "ConnectionError" in reasoner.errors[0]


def test_a_malformed_response_fails_at_the_pydantic_boundary():
    """C7's actual claim, made executable.

    The SDK raises on a response that does not match the schema. What matters is
    that the failure lands *here*, as a None plus a note, and never reaches the
    report as a half-populated object.
    """
    try:
        Shape(value="not a number", label=None)  # type: ignore[arg-type]
    except ValidationError as exc:
        error = exc
    reasoner, _ = reasoner_with(error)
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "ValidationError" in reasoner.errors[0]


def test_a_live_reasoner_with_no_key_defers_to_the_sdk(monkeypatch):
    """An unset key is not the same as no credentials.

    The SDK also resolves an `ant auth login` OAuth profile, so constructing
    with `api_key=None` must reach the SDK and let *it* decide. Short-circuiting
    on a falsy key would silently disable the reasoning plane for a user who is
    perfectly authenticated — and then print a note saying otherwise.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    seen: dict[str, object] = {}

    class _SDK:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.messages = None

    monkeypatch.setattr("anthropic.Anthropic", _SDK)
    AnthropicReasoner(None, cheap_model="c", strong_model="s")
    assert "api_key" not in seen, "a None key must not be forced onto the SDK"


# --------------------------------------------------------------------------
# GeminiReasoner — the same degradation contract, a different SDK
# --------------------------------------------------------------------------


class _GenFinish:
    def __init__(self, name: str) -> None:
        self.name = name


class _GenCandidate:
    def __init__(self, finish: str = "STOP") -> None:
        self.finish_reason = _GenFinish(finish)


class _GenResponse:
    def __init__(
        self,
        parsed: Any = None,
        *,
        finish: str = "STOP",
        candidates: list[_GenCandidate] | None = None,
        block_reason: Any = None,
    ) -> None:
        self.parsed = parsed
        self.candidates = candidates if candidates is not None else [_GenCandidate(finish)]
        self.prompt_feedback = SimpleNamespace(block_reason=block_reason)


class _Generate:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcome() if callable(self._outcome) else self._outcome
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeGemini:
    """The two attributes `GeminiReasoner` actually touches."""

    def __init__(self, outcome: Any) -> None:
        self.models = _Generate(outcome)


def gemini_with(outcome: Any) -> tuple[GeminiReasoner, FakeGemini]:
    client = FakeGemini(outcome)
    return (
        GeminiReasoner(
            client=client, cheap_model="gemini-cheap-id", strong_model="gemini-strong-id"
        ),
        client,
    )


class _Flaky:
    """Raises `error` on the first call, then returns `then` — for retry tests."""

    def __init__(self, error: Exception, then: Any) -> None:
        self.error = error
        self.then = then
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        if self.calls == 1:
            raise self.error
        return self.then


def test_gemini_a_valid_response_comes_back_as_the_schema():
    reasoner, _ = gemini_with(_GenResponse(Shape(value=2.0, label="ok")))
    result = reasoner.structured(system="s", prompt="p", schema=Shape)
    assert result == Shape(value=2.0, label="ok")
    assert reasoner.errors == []


def test_gemini_the_tier_selects_the_model():
    reasoner, client = gemini_with(_GenResponse(Shape(value=1.0, label="x")))
    reasoner.structured(system="s", prompt="p", schema=Shape, tier=Tier.CHEAP)
    reasoner.structured(system="s", prompt="p", schema=Shape, tier=Tier.STRONG)
    assert [call["model"] for call in client.models.calls] == [
        "gemini-cheap-id",
        "gemini-strong-id",
    ]


def test_gemini_the_schema_is_enforced_by_the_api_not_prompted_for():
    reasoner, client = gemini_with(_GenResponse(Shape(value=1.0, label="x")))
    reasoner.structured(system="s", prompt="p", schema=Shape)
    config = client.models.calls[0]["config"]
    assert config["response_schema"] is Shape
    assert config["response_mime_type"] == "application/json"


def test_gemini_a_safety_block_is_none_not_a_crash():
    reasoner, _ = gemini_with(_GenResponse(None, finish="SAFETY"))
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "blocked" in reasoner.errors[0]


def test_gemini_a_truncated_response_is_rejected_rather_than_half_used():
    reasoner, _ = gemini_with(_GenResponse(Shape(value=1.0, label="x"), finish="MAX_TOKENS"))
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "truncated" in reasoner.errors[0]


def test_gemini_an_empty_candidate_list_is_a_gate_block_not_an_empty_object():
    reasoner, _ = gemini_with(_GenResponse(None, candidates=[], block_reason="BLOCKED"))
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "no candidates" in reasoner.errors[0]


def test_gemini_a_transport_failure_degrades_the_dimension():
    reasoner, _ = gemini_with(ConnectionError("connection reset"))
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert "ConnectionError" in reasoner.errors[0]


# --- retry / backoff on the transient 429/503 capacity failures ----------


def test_gemini_retries_a_429_then_succeeds():
    from google.genai import errors

    sleeps: list[float] = []
    flaky = _Flaky(errors.ClientError(429, {}), _GenResponse(Shape(value=1.0, label="x")))
    client = FakeGemini(flaky)
    reasoner = GeminiReasoner(
        client=client,
        cheap_model="c",
        strong_model="s",
        retry_base=1.0,
        sleep=sleeps.append,
    )
    result = reasoner.structured(system="s", prompt="p", schema=Shape)
    assert result == Shape(value=1.0, label="x")
    assert len(client.models.calls) == 2
    assert sleeps == [1.0]
    assert reasoner.errors == []


def test_gemini_retries_a_503_then_succeeds():
    from google.genai import errors

    sleeps: list[float] = []
    flaky = _Flaky(errors.ServerError(503, {}), _GenResponse(Shape(value=1.0, label="x")))
    client = FakeGemini(flaky)
    reasoner = GeminiReasoner(
        client=client,
        cheap_model="c",
        strong_model="s",
        retry_base=1.0,
        sleep=sleeps.append,
    )
    assert reasoner.structured(system="s", prompt="p", schema=Shape) == Shape(
        value=1.0, label="x"
    )
    assert reasoner.errors == []


def test_gemini_does_not_retry_a_non_retryable_error():
    sleeps: list[float] = []
    client = FakeGemini(ConnectionError("boom"))
    reasoner = GeminiReasoner(
        client=client,
        cheap_model="c",
        strong_model="s",
        retry_base=1.0,
        sleep=sleeps.append,
    )
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert sleeps == []
    assert "ConnectionError" in reasoner.errors[0]


def test_gemini_gives_up_after_retries_and_notes_the_failure():
    from google.genai import errors

    sleeps: list[float] = []
    client = FakeGemini(_Flaky(errors.ClientError(429, {}), errors.ClientError(429, {})))
    reasoner = GeminiReasoner(
        client=client,
        cheap_model="c",
        strong_model="s",
        max_retries=1,
        retry_base=1.0,
        sleep=sleeps.append,
    )
    assert reasoner.structured(system="s", prompt="p", schema=Shape) is None
    assert sleeps == [1.0]
    assert "429" in reasoner.errors[0]


# --------------------------------------------------------------------------
# OfflineReasoner and the factory
# --------------------------------------------------------------------------


def test_the_offline_reasoner_invents_nothing():
    offline = OfflineReasoner()
    assert offline.structured(system="s", prompt="p", schema=Shape) is None
    assert "offline" in offline.note


class _SDKClient(FakeAnthropic):
    """A stand-in for `anthropic.Anthropic` with its credential attributes."""

    def __init__(self, api_key=None, auth_token=None, credentials=None, **_: object) -> None:
        super().__init__(None)
        self.api_key = api_key
        self.auth_token = auth_token
        self.credentials = credentials


class _GenSDKClient:
    """A stand-in for `google.genai.Client` that fails the way the real one does.

    Verified against google-genai 2.18.1: the real client raises `ValueError`
    at CONSTRUCTION when it can resolve no key — from the `api_key` argument,
    `GOOGLE_API_KEY` or `GEMINI_API_KEY` — unlike the Anthropic client, which
    defers that to the first request. The factory relies on that behaviour for
    its offline fallback, so a double that is easier on the caller than the SDK
    is a test that passes while the feature is broken.
    """

    def __init__(self, api_key=None, **_kw: object) -> None:
        if not (
            api_key
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
        ):
            raise ValueError("No API key was provided. Please pass a valid API key.")
        self.models = None


def test_the_gemini_factory_uses_the_live_adapter_for_a_key(monkeypatch):
    monkeypatch.setattr("google.genai.Client", lambda **kw: _GenSDKClient(**kw))
    cfg = Settings(gemini_api_key="g-test", reason_source="gemini")
    reasoner = make_reasoner(cfg)
    assert reasoner.name == "gemini"
    assert reasoner._models[Tier.CHEAP] == "gemini-3.6-flash"
    assert reasoner._models[Tier.STRONG] == "gemini-3.6-flash"


def test_the_gemini_factory_goes_offline_without_credentials(monkeypatch):
    # The SDK raises at construction, so the try/except IS the credential check
    # and the note carries the SDK's own message.
    monkeypatch.setattr("google.genai.Client", lambda **kw: _GenSDKClient(**kw))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reasoner = make_reasoner(Settings(gemini_api_key=None, reason_source="gemini"))
    assert reasoner.name == "offline"
    assert "No API key was provided" in reasoner.note


def test_the_gemini_factory_resolves_googles_own_env_vars(monkeypatch):
    """Both of them — and via the SDK, not a guard of ours.

    google-genai reads GOOGLE_API_KEY *and* GEMINI_API_KEY. A hand-written guard
    listing only one silently sends a perfectly authenticated user offline, so
    the factory delegates the whole question to the SDK.
    """
    monkeypatch.setattr("google.genai.Client", lambda **kw: _GenSDKClient(**kw))
    monkeypatch.setenv("GEMINI_API_KEY", "g-env")
    cfg = Settings(gemini_api_key=None, reason_source="gemini")
    assert make_reasoner(cfg).name == "gemini"


def test_the_factory_goes_offline_when_the_sdk_resolves_no_credentials(monkeypatch):
    # The SDK does NOT raise on missing credentials — it raises on the first
    # request. Without the probe, an unauthenticated run makes one doomed call
    # per phase and reports three transport errors instead of one honest note.
    monkeypatch.setattr("anthropic.Anthropic", lambda **kw: _SDKClient(**kw))
    reasoner = make_reasoner(Settings(anthropic_api_key=None, reason_source="anthropic"))
    assert reasoner.name == "offline"
    assert "ant auth login" in reasoner.note


def test_the_factory_uses_the_live_adapter_for_an_explicit_key(monkeypatch):
    monkeypatch.setattr("anthropic.Anthropic", lambda **kw: _SDKClient(**kw))
    cfg = Settings(anthropic_api_key="sk-ant-test", reason_source="anthropic")
    assert make_reasoner(cfg).name == "anthropic"


def test_an_oauth_profile_counts_as_credentials(monkeypatch):
    """An unset ANTHROPIC_API_KEY is not the same as no credentials.

    `ant auth login` stores a profile the SDK reads on its own. Treating a falsy
    setting as "no reasoning plane" would silently disable it for that user and
    then print a note saying no key is configured — which would be false.
    """
    monkeypatch.setattr("anthropic.Anthropic", lambda **kw: _SDKClient(credentials=object(), **kw))
    cfg = Settings(anthropic_api_key=None, reason_source="anthropic")
    assert make_reasoner(cfg).name == "anthropic"


def test_the_configured_models_reach_the_adapter(monkeypatch):
    monkeypatch.setattr("anthropic.Anthropic", lambda **kw: _SDKClient(**kw))
    cfg = Settings(
        anthropic_api_key="sk-ant-test",
        llm_cheap_model="cheap-x",
        llm_strong_model="strong-y",
        reason_source="anthropic",
    )
    reasoner = make_reasoner(cfg)
    assert reasoner._models[Tier.CHEAP] == "cheap-x"
    assert reasoner._models[Tier.STRONG] == "strong-y"


def test_the_factory_honours_an_explicit_offline_setting():
    cfg = Settings(anthropic_api_key="sk-test", reason_source="offline")
    assert make_reasoner(cfg).name == "offline"


# --------------------------------------------------------------------------
# results — PDF text handling
# --------------------------------------------------------------------------


def test_unreadable_pdfs_yield_empty_text_not_an_exception(tmp_path):
    broken = tmp_path / "RELIANCE_Q1.pdf"
    broken.write_bytes(b"this is not a pdf")
    assert results_reason.extract_text(broken) == ""


def test_a_missing_file_yields_empty_text(tmp_path):
    assert results_reason.extract_text(tmp_path / "nope.pdf") == ""


def test_filings_are_found_by_symbol_stem(tmp_path):
    for name in ("RELIANCE_Q1FY27.pdf", "reliance_q4fy26.pdf", "TCS_Q1FY27.pdf", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    found = [p.name for p in results_reason.find_filings(tmp_path, "RELIANCE.NS")]
    assert found == ["RELIANCE_Q1FY27.pdf", "reliance_q4fy26.pdf"]


def test_no_filings_directory_is_empty_not_an_error(tmp_path):
    assert results_reason.find_filings(tmp_path / "absent", "RELIANCE.NS") == []


def test_a_pdf_with_no_extractable_text_degrades_and_is_skipped(tmp_path):
    (tmp_path / "RELIANCE_Q1.pdf").write_bytes(b"not a pdf")
    stub = StubReasoner()
    assert results_reason.read_quarters(stub, tmp_path, "RELIANCE.NS") == []
    # and it says why, rather than silently reporting no quarters
    assert "no extractable text" in stub.errors[0]


def test_read_quarters_returns_nothing_when_there_are_no_filings(tmp_path):
    stub = StubReasoner()
    assert results_reason.read_quarters(stub, tmp_path, "RELIANCE.NS") == []
    assert stub.prompts == []  # no PDFs means no model calls, so no cost


def test_the_extraction_prompt_forbids_inventing_figures():
    # the prompt is the contract with the model; this pins the load-bearing part
    assert "null" in results_reason.SYSTEM
    assert "Never estimate" in results_reason.SYSTEM


# --------------------------------------------------------------------------
# news sentiment
# --------------------------------------------------------------------------


def _article(url: str, *, official: bool = False) -> NewsItem:
    return NewsItem(
        headline=f"Headline for {url}",
        url=url,
        published_at=datetime(2026, 8, 6, 9, 0, tzinfo=UTC),
        source="example",
        description="A snippet.",
        is_official=official,
    )


def test_no_articles_means_no_model_call():
    stub = StubReasoner()
    assert news_reason.summarise(stub, "RELIANCE.NS", []) is None
    assert stub.prompts == []


def test_sentiment_provenance_is_the_newest_article_not_today():
    stub = StubReasoner(
        {news_reason.Sentiment: [news_reason.Sentiment(score=0.4, themes=["retail"])]}
    )
    summary = news_reason.summarise(stub, "RELIANCE.NS", [_article("https://a")])
    assert summary is not None
    assert summary.prov.as_of == date(2026, 8, 6)
    assert summary.prov.source == "llm:stub"


def test_labels_for_articles_we_never_sent_are_dropped():
    # the model is told not to invent articles; this is what makes that
    # enforceable rather than aspirational
    stub = StubReasoner(
        {
            news_reason.Sentiment: [
                news_reason.Sentiment(
                    score=0.1,
                    labels=[
                        ArticleSentiment(url="https://a", sentiment="positive", theme="retail"),
                        ArticleSentiment(url="https://invented", sentiment="negative", theme="x"),
                    ],
                )
            ]
        }
    )
    summary = news_reason.summarise(stub, "RELIANCE.NS", [_article("https://a")])
    assert summary is not None
    assert [label.url for label in summary.labels] == ["https://a"]
    assert "dropped 1 sentiment label" in stub.errors[0]


def test_an_out_of_range_score_is_clamped():
    stub = StubReasoner({news_reason.Sentiment: [news_reason.Sentiment(score=4.2)]})
    summary = news_reason.summarise(stub, "RELIANCE.NS", [_article("https://a")])
    assert summary is not None
    assert summary.score == pytest.approx(1.0)


def test_official_sources_are_marked_in_the_prompt():
    stub = StubReasoner()
    news_reason.summarise(stub, "RELIANCE.NS", [_article("https://nse", official=True)])
    _schema, _tier, prompt = stub.prompts[0]
    assert "[OFFICIAL]" in prompt


def test_a_failed_sentiment_call_is_none_not_a_neutral_score():
    # 0.0 would read as "the coverage is balanced" — a manufactured finding
    stub = StubReasoner()
    assert news_reason.summarise(stub, "RELIANCE.NS", [_article("https://a")]) is None


# --------------------------------------------------------------------------
# synthesis — the anti-hallucination brief
# --------------------------------------------------------------------------


def test_the_brief_lists_every_figure_with_its_provenance(full_evidence):
    brief = synthesis.evidence_brief(full_evidence)
    assert "pe = 24.0  (yfinance, 2026-08-07)" in brief
    assert "rsi_14 = 55.0  (computed, 2026-08-07)" in brief
    assert "last_close = 1300.0" in brief
    assert "percentile_pe = 25.0" in brief
    assert "news_score = 0.3" in brief


def test_the_brief_states_what_is_missing(full_evidence):
    full_evidence.fundamentals = {}
    brief = synthesis.evidence_brief(full_evidence)
    assert "# fundamentals: no data" in brief


def test_the_brief_reports_coverage_so_absence_is_visible(full_evidence):
    brief = synthesis.evidence_brief(full_evidence)
    assert "# coverage (dimension: state, as_of):" in brief
    assert "#   consensus: fresh" in brief


def test_synthesis_uses_the_strong_model(full_evidence):
    stub = StubReasoner()
    synthesis.write_narrative(stub, full_evidence, band=6)
    _schema, tier, _prompt = stub.prompts[0]
    assert tier is Tier.STRONG


def test_synthesis_tells_the_model_the_band_it_may_nudge(full_evidence):
    stub = StubReasoner()
    synthesis.write_narrative(stub, full_evidence, band=7)
    _schema, _tier, prompt = stub.prompts[0]
    assert "scored this instrument 7/10" in prompt


def test_the_synthesis_prompt_forbids_uncited_numbers():
    assert "Do not state any number that is not in the EVIDENCE block" in synthesis.SYSTEM
    assert "cites" in synthesis.SYSTEM


def test_a_failed_synthesis_is_none(full_evidence):
    assert synthesis.write_narrative(StubReasoner(), full_evidence, band=6) is None


def test_the_narrative_adjustment_is_clamped_at_construction():
    from stockscore.evidence import Narrative

    assert Narrative(thesis=Claim(text="x"), adjustment=9.0).adjustment == pytest.approx(1.0)
    assert Narrative(thesis=Claim(text="x"), adjustment=-9.0).adjustment == pytest.approx(-1.0)


def test_quarter_facts_doubles_as_the_extraction_schema():
    # the store's shape and the wire contract are the same object, so an
    # extraction that validates cannot fail to fit the store
    assert (
        results_reason.QuarterSet(quarters=[QuarterFacts(period="Q1 FY27")]).quarters[0].revenue
        is None
    )


def test_extract_text_respects_the_page_and_char_budget(tmp_path: Path):
    # not a real PDF, so this only pins that the limits are plumbed through and
    # the failure path still returns a string
    assert results_reason.extract_text(tmp_path / "x.pdf", max_pages=1, max_chars=10) == ""
