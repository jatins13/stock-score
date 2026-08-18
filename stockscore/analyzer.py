"""Analyzer dispatch — doc 4 §02, §06.

The multi-asset down-payment, built today with exactly one child class. That is
not premature abstraction: doc 4 §06 lists "write v1 as `EquityAnalyzer`, not
'the analyzer'" under *do now, cheap, hard to retrofit*, because the alternative
is unpicking `if asset_class == ...` branches out of a shared spine later.

The rule that keeps it clean: **never put asset-class-specific logic above the
analyzer.** The moment the spine knows which class it is serving, the boundary
has leaked.
"""

import asyncio
from abc import ABC, abstractmethod
from datetime import date
from typing import Any

from pydantic import BaseModel

from stockscore import db, guardrails, report, scoring
from stockscore.compute import ownership as ownership_mod
from stockscore.compute import peers as peers_mod
from stockscore.compute import ratios as ratios_mod
from stockscore.compute import technicals as tech_mod
from stockscore.config import Settings, profile_for, settings
from stockscore.coverage import classify, confidence, fill_coverage
from stockscore.evidence import (
    ConsensusBlock,
    Datum,
    EvidenceStore,
    OwnershipBlock,
    PriceBar,
    PriceBlock,
    Provenance,
    SectionStatus,
    Verdict,
)
from stockscore.instrument import AssetClass, Instrument
from stockscore.reason import make_reasoner
from stockscore.reason import news as news_reason
from stockscore.reason import results as results_reason
from stockscore.reason import synthesis as synthesis_reason
from stockscore.reason.base import Reasoner
from stockscore.sources import make_market_source
from stockscore.sources.base import MarketSnapshot, MarketSource
from stockscore.sources.market import bars_to_frame, frame_to_bars


class AnalysisResult(BaseModel):
    """What one run produces. Verdict stays `None` until build-plan Step 5 —
    and it is a typed slot, not a score column (doc 4 §05)."""

    instrument: Instrument
    run_date: date
    confidence: float
    verdict: dict[str, Any] | None = None
    report_path: str | None = None
    #: dimensions that failed or fell back. A cache hit is NOT one of these —
    #: serving today's stored run is the system working as designed.
    degraded: list[str] = []
    from_cache: bool = False


class BaseAnalyzer(ABC):
    """The shared spine. Subclasses override only which agents run and what
    verdict comes out."""

    def __init__(
        self,
        market: MarketSource | None = None,
        cfg: Settings | None = None,
        reasoner: Reasoner | None = None,
    ) -> None:
        self.cfg = cfg or settings()
        #: default adapter comes from Settings.market_source ("yfinance" | "kite")
        self.market = market or make_market_source(self.cfg)
        #: and the reasoning plane from Settings.reason_source ("anthropic" |
        #: "offline"). Injected in tests, same as `market`.
        self.reasoner = reasoner or make_reasoner(self.cfg)

    # -- the template method -----------------------------------------------

    def run(self, inst: Instrument, *, force: bool = False) -> AnalysisResult:
        """SHARED. This is the `run_analysis` boundary from doc 3 S3: it touches
        no HTTP and no queue internals, so the day it becomes a worker task the
        transition costs nothing."""
        instrument_id = db.upsert_instrument(inst)
        inst = inst.model_copy(update={"id": instrument_id})
        today = date.today()

        if not force and (existing := db.find_run(instrument_id, today)) is not None:
            # doc 3 §04 — UNIQUE(instrument_id, trading_date) as idempotency
            # guard: two requests for the same stock on the same day do not
            # launch two fan-outs.
            return AnalysisResult(
                instrument=inst,
                run_date=today,
                confidence=existing["confidence"] or 0.0,
                verdict=existing["verdict"],
                report_path=existing["artifact_path"],
                from_cache=True,
            )

        ev = asyncio.run(self.build_evidence(inst))
        # The fetch is what learns the sector/industry/long name, so the row has
        # to be written again now that we know them. Cheap because the upsert
        # merges meta (`meta || EXCLUDED.meta`) rather than replacing it.
        db.upsert_instrument(ev.instrument)

        profile = profile_for(inst.asset_class)
        fill_coverage(ev, profile)
        conf = confidence(ev, profile)

        verdict = self.verdict(ev)  # DIVERGES per class
        # Once a score exists it owns the confidence figure: `weights_used` is a
        # direct measurement of how much of the rubric was populated, where
        # coverage is only a proxy for it (see scoring.rubric_confidence).
        if verdict is not None:
            conf = verdict.score.confidence
        verdict_json = verdict.model_dump(mode="json") if verdict is not None else None
        path = report.save(ev, self.cfg.report_dir, confidence=conf, verdict=verdict)

        db.save_run(
            instrument_id,
            ev.run_date,
            ev.to_jsonb(),
            confidence=conf,
            verdict=verdict_json,
            artifact_path=str(path),
            status="degraded" if ev.degraded else "ok",
        )
        return AnalysisResult(
            instrument=inst,
            run_date=ev.run_date,
            confidence=conf,
            verdict=verdict_json,
            report_path=str(path),
            degraded=ev.degraded,
        )

    # -- what subclasses supply --------------------------------------------

    @abstractmethod
    async def build_evidence(self, inst: Instrument) -> EvidenceStore: ...

    @abstractmethod
    def verdict(self, ev: EvidenceStore) -> Verdict | None: ...


class EquityAnalyzer(BaseAnalyzer):
    """India and US equities. US is adapter selection by `market`, not new
    logic (doc 4 §03)."""

    async def build_evidence(self, inst: Instrument) -> EvidenceStore:
        peer_symbols = self.cfg.peers_for(inst.symbol)

        # doc 2 C2: independent, I/O-bound network calls — the textbook case for
        # asyncio. yfinance is synchronous, so each call goes through
        # `to_thread`; without that, `gather` would run them strictly in series.
        # `return_exceptions=True` is the degradation contract: one dead peer
        # must not take the run down.
        target_task = asyncio.to_thread(
            self.market.fetch, inst.symbol, period=self.cfg.history_period
        )
        # peers only need `info` for the comparison table, so a short window
        # keeps four extra calls cheap
        peer_tasks = [asyncio.to_thread(self.market.fetch, s, period="1mo") for s in peer_symbols]
        results = await asyncio.gather(target_task, *peer_tasks, return_exceptions=True)

        target = results[0]
        if isinstance(target, BaseException):
            raise RuntimeError(f"{inst.symbol}: market fetch failed outright") from target

        peer_snaps: dict[str, MarketSnapshot] = {}
        degraded: list[str] = list(target.errors)
        for symbol, res in zip(peer_symbols, results[1:], strict=True):
            if isinstance(res, BaseException):
                degraded.append(f"peer {symbol}: {type(res).__name__}: {res}")
            else:
                peer_snaps[symbol] = res

        return self._assemble(inst, target, peer_snaps, degraded)

    def verdict(self, ev: EvidenceStore) -> Verdict | None:
        """Score, narrate, then check the narrative against the numbers.

        The order is the point (doc 2 §07 Step 5). The rubric runs first over
        evidence alone, so the band exists before any model sees it and cannot
        be talked into a different value — the model is handed the band and may
        move it by one. Then every figure in its prose is verified back against
        the store, and anything that does not trace is flagged for the report
        rather than quietly shipped.
        """
        profile = profile_for(ev.instrument.asset_class)
        base_score = scoring.score(ev, profile)

        narrative = synthesis_reason.write_narrative(self.reasoner, ev, band=base_score.band)
        ev.degraded.extend(self._drain_reasoner())

        if narrative is None:
            return Verdict(score=base_score)

        flagged, uncited = guardrails.verify_narrative(narrative, ev)
        for key in guardrails.unknown_citations(narrative, ev):
            uncited.append(f"narrative cited unknown evidence key {key!r}")

        # Re-score WITH the narrative so the ±1 nudge lands, but only once the
        # fact-check has run: an adjustment justified by a fabricated number is
        # not an adjustment worth honouring.
        if flagged:
            ev.degraded.append(
                f"synthesis: {len(flagged)} figure(s) in the narrative did not trace "
                "to evidence — nudge withheld"
            )
            return Verdict(score=base_score, narrative=narrative, flagged=flagged + uncited)

        final = scoring.score(ev, profile, narrative=narrative)
        return Verdict(score=final, narrative=narrative, flagged=uncited)

    def _drain_reasoner(self) -> list[str]:
        """Move the reasoner's accumulated notes into the run's degradations.

        Drained rather than read, so a second phase never re-reports the first
        phase's problems — the same reason `MarketSnapshot.errors` is consumed
        once."""
        notes, self.reasoner.errors[:] = list(self.reasoner.errors), []
        return notes

    # -- assembly ----------------------------------------------------------

    def _assemble(
        self,
        inst: Instrument,
        snap: MarketSnapshot,
        peer_snaps: dict[str, MarketSnapshot],
        degraded: list[str],
    ) -> EvidenceStore:
        assert inst.id is not None
        today = date.today()
        profile = profile_for(inst.asset_class)
        # NOTE: pydantic COPIES the list it validates, so `ev.degraded is not
        # degraded`. Every append past this line must target `ev.degraded` —
        # appending to the local would silently drop the note. This is the
        # Python equivalent of handing out a defensive copy and then writing to
        # the original, and it is a easy one to lose an afternoon to.
        ev = EvidenceStore(instrument=inst, run_date=today, degraded=degraded)

        if snap.info:
            inst.meta.update(
                {k: snap.info[k] for k in ("longName", "sector", "industry") if k in snap.info}
            )
            if "currency" in snap.info:
                inst.currency = str(snap.info["currency"])

        # --- price: fetch -> persist -> read back -------------------------
        # Always round-tripping through Postgres means `compute/` runs against
        # the stored series, so the cache path is exercised on every run rather
        # than only on the day the network is down.
        bar_prov: Provenance | None = None
        if snap.bars is not None and snap.as_of is not None:
            db.upsert_bars(
                inst.id, [PriceBar(**row) for row in frame_to_bars(snap.bars)], self.market.name
            )
            bar_prov = Provenance(source=self.market.name, as_of=snap.as_of)

        stored = db.load_bars(inst.id)
        if stored:
            if bar_prov is None:
                # live fetch failed; serve the last thing we know and let the
                # freshness badge tell the reader how old it is
                bar_prov = Provenance(source=f"{self.market.name} (cached)", as_of=stored[-1].date)
                ev.degraded.append("price: live fetch failed, using stored bars")
            ev.price = PriceBlock(bars=stored, prov=bar_prov)
            ev.coverage["price"] = classify(bar_prov.as_of, "price", profile)

        # --- technicals: pure, derived from the bars above ----------------
        if ev.price is not None and len(ev.price.bars) >= 2:
            ev.technicals = tech_mod.all_technicals(bars_to_frame(ev.price.bars))

        # --- fundamentals -------------------------------------------------
        if snap.info:
            as_of = snap.as_of or today
            ev.fundamentals = ratios_mod.extract(snap.info, as_of, source=self.market.name)
            if ev.fundamentals:
                ev.coverage["fundamentals"] = classify(as_of, "fundamentals", profile)

        # --- consensus ----------------------------------------------------
        if snap.consensus:
            prov = Provenance(source=self.market.name, as_of=snap.as_of or today)
            count = snap.consensus.get("analyst_count")
            ev.consensus = ConsensusBlock(
                analyst_count=int(count) if count is not None else None,
                target_mean=_maybe(snap.consensus.get("target_mean"), prov),
                target_median=_maybe(snap.consensus.get("target_median"), prov),
                recommendation_mean=_maybe(snap.consensus.get("recommendation_mean"), prov),
            )
            ev.coverage["consensus"] = classify(prov.as_of, "consensus", profile)
        else:
            ev.coverage["consensus"] = SectionStatus.missing(
                "no analyst coverage returned for this symbol"
            )

        # --- peers --------------------------------------------------------
        if peer_snaps and ev.fundamentals:
            as_of = snap.as_of or today
            peer_ratios: dict[str, dict[str, Datum]] = {}
            names: dict[str, str] = {}
            for symbol, peer in peer_snaps.items():
                if not peer.info:
                    continue
                peer_ratios[symbol] = ratios_mod.extract(
                    peer.info, peer.as_of or as_of, source=self.market.name
                )
                if "longName" in peer.info:
                    names[symbol] = str(peer.info["longName"])
            if peer_ratios:
                ev.peers = peers_mod.build_table(
                    inst.symbol, ev.fundamentals, peer_ratios, names=names
                )
                ev.coverage["peers"] = classify(as_of, "peers", profile)

        # --- ownership: levels now, flows once there is history ------------
        # Persist-then-read, same shape as the price path above: today's
        # snapshot goes into `ownership_snapshot` before anything is computed
        # from it, so the history that makes a delta possible accumulates as a
        # side effect of ordinary runs rather than needing a backfill job.
        if snap.info:
            as_of = snap.as_of or today
            holdings = ownership_mod.extract(snap.info, as_of, source=self.market.name)
            if holdings:
                db.upsert_ownership(
                    inst.id,
                    as_of,
                    {name: d.value for name, d in holdings.items()},
                    self.market.name,
                )
                block = OwnershipBlock(holdings=holdings)
                if (earlier := db.previous_ownership(inst.id, as_of)) is not None:
                    previous_as_of, previous = earlier
                    block.deltas = ownership_mod.deltas(holdings, previous)
                    block.previous_as_of = previous_as_of
                ev.ownership = block
                ev.coverage["ownership_flows"] = classify(as_of, "ownership_flows", profile)

        # --- news: read the corpus the cron has been appending -------------
        # A read, never a fetch. The report must not depend on a live news API
        # being up, and the cron has already paid that cost (doc 2 §07 Step 3).
        ev.news = db.load_news(inst.id, days=self.cfg.news_window_days)
        if ev.news:
            ev.coverage["news"] = classify(ev.news[0].published_at.date(), "news", profile)
        else:
            ev.coverage["news"] = SectionStatus.missing(
                "no stored articles in the last "
                f"{self.cfg.news_window_days} days — run stockscore.jobs.ingest_news"
            )

        # --- reasoning plane (doc 2 §07 Step 4) ----------------------------
        # Both phases are cheap-model work over documents we already hold, and
        # both degrade to explicit no-data. Note neither can *invent* a
        # dimension: with no PDFs there are no quarters, and with no stored
        # articles there is no sentiment.
        ev.quarters = results_reason.read_quarters(self.reasoner, self.cfg.filings_dir, inst.symbol)
        if ev.quarters:
            ev.coverage["results"] = classify(today, "results", profile)
        else:
            ev.coverage["results"] = SectionStatus.missing(
                f"no readable results PDFs in {self.cfg.filings_dir}"
            )

        if ev.news:
            ev.news_summary = news_reason.summarise(self.reasoner, inst.symbol, ev.news)
            if ev.news_summary is None:
                # articles are stored but unlabelled: the section still renders
                # the headlines, it just carries no sentiment score
                ev.degraded.append("news: sentiment unavailable, showing headlines only")

        ev.degraded.extend(self._drain_reasoner())
        if isinstance(note := getattr(self.reasoner, "note", None), str):
            ev.degraded.append(note)

        # --- valuation: scored from ratios, so it is present iff they are ---
        # doc 5 §01's own-5yr-median anchors need a stored history of multiples
        # we do not keep yet; scoring.score_valuation uses absolute bands from
        # scoring.yaml instead, and those are as fresh as the ratios they read.
        if ev.fundamentals:
            ev.coverage["valuation"] = ev.coverage.get(
                "fundamentals", SectionStatus.missing()
            ).model_copy()

        return ev


def _maybe(value: Any, prov: Provenance) -> Datum | None:
    return Datum.of(float(value), prov) if value is not None else None


#: doc 4 §02 — dispatch by class. One entry today; adding CommodityAnalyzer
#: later is a new row here and a new file, never an edit to the spine.
ANALYZERS: dict[AssetClass, type[BaseAnalyzer]] = {
    AssetClass.EQUITY: EquityAnalyzer,
}


def run_analysis(inst: Instrument, *, force: bool = False) -> AnalysisResult:
    """THE boundary (doc 3 S3, doc 4 §02).

    Inline in v1, a queued worker task at product scale — and the transition
    costs nothing precisely because this signature never mentions HTTP.
    """
    try:
        analyzer_cls = ANALYZERS[inst.asset_class]
    except KeyError:
        raise NotImplementedError(f"no analyzer for asset_class={inst.asset_class}") from None
    return analyzer_cls().run(inst, force=force)
