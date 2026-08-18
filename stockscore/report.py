"""Report rendering — evidence in, one self-contained HTML file out.

Two rules from the docs shape this file:

* **doc 3 S2** — the report is a VIEW of structured data, never the source of
  truth. Nothing is computed here. If you find yourself doing arithmetic in
  this module, it belongs in `compute/`.
* **doc 5 §02** — a section is never empty. Every dimension renders as fresh,
  stale-with-an-age-badge, or an explicit no-data. The state is itself honest
  information, so the reader always knows how much to trust what they see.

PDF is deliberately optional. WeasyPrint needs system libraries (on macOS:
`brew install pango gdk-pixbuf libffi`), and a missing brew formula must never
be the thing that blocks a run. The HTML is self-contained — the chart is an
embedded base64 PNG, so it is one file you can mail to yourself.
"""

import base64
import io
import json
from datetime import datetime
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no GUI backend on a server or in a cron
import matplotlib.pyplot as plt

from stockscore.compute import candles
from stockscore.evidence import (
    DIMENSIONS,
    EvidenceStore,
    Freshness,
    NewsSummary,
    PeerRow,
    QuarterFacts,
    Verdict,
)
from stockscore.instrument import report_stem

#: The handful of palette steps the matplotlib fallback needs. Duplicated from
#: the CSS custom properties above rather than parsed out of them — two
#: renderers, one palette, and a regex over a stylesheet to keep them in sync
#: would be worse than the four lines it saves.
SURFACE = "#1a1a19"
GRIDLINE = "#2c2c2a"
MUTED = "#898781"
ACCENT = "#3987e5"

_BADGE = {
    Freshness.FRESH: ("●", "fresh"),
    Freshness.STALE: ("◐", "stale"),
    Freshness.MISSING: ("○", "no data"),
}

_TITLES = {
    "price": "Price & history",
    "technicals": "Technicals",
    "fundamentals": "Fundamentals",
    "valuation": "Valuation",
    "consensus": "Analyst consensus",
    "peers": "Peer positioning",
    "results": "Quarterly results",
    "news": "News & sentiment",
    "ownership_flows": "Ownership & flows",
}

#: Plain-English explanation per metric key. Presentation text, so it lives
#: here rather than beside the arithmetic — `compute/` should not know that a
#: reader exists.
#:
#: Every key `ratios.extract` and `technicals.all_technicals` can produce has an
#: entry, and a test enforces that, so a new metric cannot ship unexplained. The
#: wording says what the number MEANS and which direction is good; it does not
#: say what to do about it, which would be advice rather than a legend.
GLOSSARY: dict[str, str] = {
    # -- valuation: what you pay -------------------------------------------
    "pe": "Price ÷ last 12 months' earnings per share. How many years of "
    "current profit the price represents. Lower is cheaper; meaningless when "
    "the company is loss-making, which is why it goes missing rather than negative.",
    "forward_pe": "The same ratio against analysts' forecast earnings instead "
    "of reported ones. Lower than trailing P/E implies profits are expected to grow.",
    "pb": "Price ÷ book value per share. What the market pays for each rupee of "
    "net assets. Below 1 means the market values the company at less than its "
    "balance sheet; normal for banks, a warning elsewhere.",
    "ev_ebitda": "Enterprise value ÷ operating earnings. Like P/E but counts debt "
    "and ignores tax and depreciation, so it compares companies with different "
    "borrowing. Lower is cheaper.",
    "market_cap": "Share price times shares outstanding — the price of the whole company.",
    "dividend_yield": "Annual dividend ÷ price. The cash return from holding, "
    "before any change in the share price.",
    "ev/ebitda": "Enterprise value ÷ operating earnings — the same ratio as "
    "`ev_ebitda`, spelled for the reader rather than for the store.",
    "valuation sub-score": "How cheap the company looks, 0-100. The mean of P/E, "
    "P/B and EV/EBITDA, each scored against absolute bands in scoring.yaml — "
    "deliberately independent of the peer table, which measures rank instead.",
    # -- fundamentals: what you get ----------------------------------------
    "roe": "Return on equity: profit ÷ shareholders' funds. How hard the "
    "owners' capital works. Higher is better; sustained 15%+ is strong.",
    "profit_margin": "Net profit ÷ revenue. What survives of each rupee of sales "
    "after every cost, including tax and interest.",
    "operating_margin": "Operating profit ÷ revenue — the same idea before "
    "interest and tax, so it reflects the business rather than its financing.",
    "revenue_growth": "Change in sales against the same period a year earlier.",
    "earnings_growth": "Change in profit against the same period a year earlier. "
    "Diverging from revenue growth means margins moved.",
    "debt_to_equity": "Borrowings ÷ shareholders' funds, as a percentage. "
    "Leverage: it amplifies returns in good years and losses in bad ones. "
    "Lower is safer; what counts as high is industry-specific.",
    "current_ratio": "Short-term assets ÷ short-term liabilities. Above 1 means "
    "the next year's bills are covered by assets already on hand.",
    # -- technicals: what the price has been doing --------------------------
    "sma_50": "Average closing price of the last 50 trading days — the "
    "medium-term trend with daily noise removed.",
    "sma_200": "Average close of the last 200 trading days. The conventional "
    "line between a long-term uptrend and downtrend: price above it is the "
    "first, below it the second.",
    "ema_20": "A 20-day average that weights recent days more heavily, so it "
    "turns sooner than a simple average.",
    "rsi_14": "Relative strength index, 0-100: how much of the last 14 days' "
    "movement was upward. Above 70 is conventionally overbought, below 30 "
    "oversold — a measure of stretch, not of value.",
    "macd": "The gap between a fast and a slow moving average. Positive means "
    "short-term momentum is running ahead of long-term.",
    "macd_signal": "A smoothed version of MACD. Crossings between the two are "
    "the signal traders watch.",
    "macd_hist": "MACD minus its signal line. Positive and rising means "
    "upward momentum is still building; shrinking means it is fading.",
    "bb_upper": "Two standard deviations above the 20-day average. Price rarely "
    "sits above it for long.",
    "bb_lower": "Two standard deviations below the 20-day average — the same "
    "boundary underneath.",
    "atr_14": "Average true range: the typical daily price swing over 14 days, "
    "in rupees. A volatility measure, with no direction in it.",
    "week52_position": "Where the price sits in its 52-week range, 0-100. "
    "0 is the year's low, 100 the year's high.",
    "volume_trend": "Recent average volume ÷ its longer-run average. Above 1 "
    "means unusually heavy trading, which makes any move more meaningful.",
    # -- ownership ----------------------------------------------------------
    "insider_pct": "Share of the company held by insiders, as the data provider "
    "counts them. For an Indian company with a promoter group this lands near "
    "the promoter stake, but it is NOT read from a shareholding-pattern filing "
    "and a company without a promoter will show a small figure legitimately.",
    "institutional_pct": "Share held by institutions — funds, insurers, foreign "
    "investors. Rising institutional ownership is usually read as conviction.",
    # -- price: the four headline numbers ------------------------------------
    "last close": "The most recent trading day's closing price.",
    "day high": "The highest price the stock traded at on the last trading day.",
    "day low": "The lowest price the stock traded at on the last trading day.",
    "volume": "Shares traded on the last trading day. Alone it says little; "
    "against its own history (see `volume_trend`) it says a lot.",
    # -- consensus: what the street says -------------------------------------
    "analysts": "How many analysts the provider has coverage from. Thin "
    "coverage deserves less trust in the mean target and rating.",
    "target mean": "The mean of analysts' 12-month price targets. Where the "
    "street, on average, expects the price to be a year from now.",
    "target median": "The middle analyst's 12-month price target. Robust to "
    "one outlier; how far it sits from the mean shows disagreement.",
    "rating (1=buy)": "The mean analyst rating: 1 is a strong buy, 5 a strong "
    "sell. A number between is the market's consensus appetite for the stock.",
    # -- news: what the coverage says ----------------------------------------
    "sentiment (-1..1)": "The labelled headlines' mean sentiment, -1 (negative) "
    "to +1 (positive), computed by the reasoning plane from stored articles.",
    "articles labelled": "How many of the recent headlines the reasoning plane "
    "managed to label. Fewer labels mean the score rests on thinner evidence.",
}

#: What each rubric dimension's sub-score is measuring. The verdict block prints
#: dimension names, not metric names, and the two namespaces do not coincide —
#: `scoring.yaml` anchors on derived quantities (`price_vs_sma200`,
#: `target_upside_pct`) that never appear as a displayed key.
DIMENSION_NOTES: dict[str, str] = {
    "fundamentals": "Quality of the business: margins, growth, returns on "
    "capital and leverage — scored against absolute bands, not against peers.",
    "valuation": "The price of that business: P/E, P/B and EV/EBITDA against "
    "absolute bands. Deliberately independent of the peer table, so one number "
    "does not carry a quarter of the rubric twice.",
    "technicals": "What the price itself has been doing: position against the "
    "200-day average, MACD momentum, and whether volume confirms the move.",
    "consensus": "Analysts' price targets and buy/sell ratings — an outside "
    "view, weighted by how far the mean target sits from the current price.",
    "peers": "Where this company ranks against its hand-picked comparison set "
    "on the same ratios.",
    "results": "The most recent quarterly numbers: revenue direction and margin.",
    "news": "Sentiment across stored articles from the last 30 days, labelled "
    "per article rather than in aggregate.",
    "ownership_flows": "Who owns the stock and how that is changing. Carries "
    "weight in the rubric but is not scored — see the section below.",
}

CSS = """
/* Dark by design, not by inversion. Every value below is a step from the
   validated dark palette in the dataviz reference: the surfaces and inks are
   its chart-chrome rows, and the four status colours are its fixed status
   palette rather than four greens somebody liked. The one place taste was
   overruled by measurement is the candle pair — see UP/DOWN in CHART_JS. */
:root {
  color-scheme: dark;
  --plane:#0d0d0d;      /* page */
  --surface:#1a1a19;    /* cards, and the chart surface the palette validates */
  --raised:#232322;     /* stat tiles inside a card */
  --ink:#ffffff;
  --ink-2:#c3c2b7;
  --muted:#898781;      /* axis, labels, anything recessive */
  --line:#2c2c2a;       /* hairline rules */
  --edge:rgba(255,255,255,.10);
  --accent:#3987e5;
  --good:#0ca30c; --warning:#fab219; --critical:#d03b3b;
  --up:#199e70; --down:#d95926;
  /* the freshness badges ARE status, so they take status colours */
  --fresh:var(--good); --stale:var(--warning); --missing:var(--muted);
}
* { box-sizing: border-box; }
/* Load-bearing, not boilerplate. `hidden` is only `display:none` from the UA
   stylesheet, so ANY class rule setting display beats it — and `.controls` sets
   flex while `canvas` sets block. Without this line the no-JS reader gets live
   buttons that do nothing above an empty 400px canvas, which is the one
   rendering nobody would ever see in normal use. */
[hidden] { display: none !important; }
body { font: 15px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif;
       margin: 0 auto; padding: 44px 24px 56px; max-width: 960px;
       color: var(--ink); background: var(--plane);
       -webkit-font-smoothing: antialiased; }
h1 { font-size: 30px; font-weight: 650; letter-spacing: -.02em; margin: 0 0 4px; }
h3 { font-size: 12px; text-transform: uppercase; letter-spacing: .07em;
     color: var(--ink-2); margin: 22px 0 8px; }
.sub { color: var(--muted); font-size: 13.5px; margin: 0 0 26px; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
input, button { accent-color: var(--accent); }

/* one card per dimension, so a section's boundaries are visible even when its
   body is a single line of "no data" */
section.dim { background: var(--surface); border: 1px solid var(--edge);
              border-radius: 12px; padding: 17px 20px 20px; margin: 14px 0; }
h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .08em;
     color: var(--ink-2); font-weight: 600; margin: 0 0 15px; padding-bottom: 11px;
     border-bottom: 1px solid var(--line);
     display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.badge { font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
         letter-spacing: 0; text-transform: none; border: 1px solid transparent;
         white-space: nowrap; }
.badge.fresh   { color: var(--good);     background: rgba(12,163,12,.12);
                 border-color: rgba(12,163,12,.30); }
.badge.stale   { color: var(--warning);  background: rgba(250,178,25,.12);
                 border-color: rgba(250,178,25,.30); }
.badge.missing { color: var(--muted);    background: rgba(137,135,129,.12);
                 border-color: rgba(137,135,129,.28); }
.empty { color: var(--muted); font-style: italic; padding: 4px 0; }

table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { text-align: right; padding: 9px 10px; border-bottom: 1px solid var(--line);
         font-variant-numeric: tabular-nums; }
th { font-weight: 600; color: var(--muted); font-size: 10.5px; letter-spacing: .07em;
     text-transform: uppercase; }
th:first-child, td:first-child { text-align: left; font-variant-numeric: normal; }
tbody tr:last-child td { border-bottom: 0; }
tr.target { background: rgba(57,135,229,.10); font-weight: 600; }
tr.target td:first-child { box-shadow: inset 2px 0 var(--accent); }
td small { color: var(--muted); font-weight: 400; }

.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(172px, 1fr)); gap: 10px; }
.cell { background: var(--raised); border: 1px solid var(--edge); border-radius: 10px;
        padding: 11px 13px; }
.cell .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase;
           letter-spacing: .07em; }
.cell .v { font-size: 19px; margin-top: 3px; font-variant-numeric: tabular-nums; }

img { width: 100%; border: 1px solid var(--edge); border-radius: 8px; }
.foot { margin-top: 34px; padding-top: 16px; border-top: 1px solid var(--line);
        color: var(--muted); font-size: 11.5px; line-height: 1.7; }

/* Status panels. Tint + a 3px rail rather than a full-strength fill: the point
   is to be findable while scrolling, not to shout over the numbers. */
.warn, .alarm { border-radius: 10px; padding: 12px 16px; margin: 16px 0; font-size: 13px;
                border: 1px solid; border-left-width: 3px; }
.warn  { background: rgba(250,178,25,.07); border-color: rgba(250,178,25,.30);
         border-left-color: var(--warning); }
.alarm { background: rgba(208,59,59,.08); border-color: rgba(208,59,59,.32);
         border-left-color: var(--critical); }
.warn ul, .alarm ul { margin: 8px 0 0; padding-left: 18px; color: var(--ink-2); }

.verdict { display: flex; align-items: center; gap: 26px; flex-wrap: wrap;
           background: var(--surface); border: 1px solid var(--edge);
           border-radius: 14px; padding: 20px 24px; margin: 20px 0 10px; }
.band { font-size: 48px; font-weight: 700; line-height: 1;
        font-variant-numeric: tabular-nums; }
.band small { font-size: 15px; font-weight: 500; color: var(--muted); }
.bars { flex: 1; min-width: 320px; display: grid;
        grid-template-columns: 124px 1fr 40px 44px; gap: 6px 12px;
        align-items: center; font-size: 12px; color: var(--ink-2); }
.bar { background: rgba(255,255,255,.07); border-radius: 999px; height: 8px; overflow: hidden; }
/* length is the encoding; colour only restates it, and the number beside it
   means neither has to be read alone */
.bar span { display: block; height: 100%; border-radius: 999px; background: var(--good); }
.bar span.low { background: var(--critical); }
.bar span.mid { background: var(--warning); }
.val { color: var(--ink); text-align: right; font-variant-numeric: tabular-nums; }
.wt { color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }

blockquote { margin: 0 0 16px; padding: 2px 0 2px 16px; font-size: 16px;
             border-left: 3px solid var(--accent); }
.cites { font-size: 10.5px; color: var(--muted); font-family: ui-monospace, monospace;
         margin-top: 5px; }
ul.claims { padding-left: 18px; margin: 0; }
ul.claims li { margin-bottom: 10px; }
.sent { font-weight: 600; }
.sent.positive { color: var(--up); }
.sent.negative { color: var(--down); }
.sent.neutral  { color: var(--muted); }

/* Explanations live on the tile, not under the grid: hovering a stat (or a
   dimension row in the verdict) reads what it means, so a thirteen-metric
   section never grows a wall of prose it wasn't asked for. Pure CSS — no JS,
   and the text is carried in the attribute it renders from. */
.cell, .bars > div:first-child { position: relative; }
[data-tip] { cursor: help; }
[data-tip]::after { content: attr(data-tip); position: absolute; top: calc(100% + 9px);
                    left: 0; z-index: 6; width: max-content; max-width: 320px;
                    background: var(--surface); border: 1px solid var(--edge);
                    border-radius: 9px; padding: 9px 11px; font-size: 12.5px;
                    line-height: 1.5; color: var(--ink-2); box-shadow: 0 8px 22px rgba(0,0,0,.5);
                    opacity: 0; pointer-events: none; transition: opacity .12s ease; }
[data-tip]:hover::after { opacity: 1; }

.chart { margin-top: 14px; }
.controls { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center;
            margin-bottom: 10px; }
.controls .set { display: flex; gap: 4px; }
.controls .lbl { font-size: 10.5px; color: var(--muted); text-transform: uppercase;
                 letter-spacing: .07em; }
.controls button { font: inherit; font-size: 12px; padding: 4px 11px; cursor: pointer;
                   border: 1px solid var(--edge); background: transparent;
                   color: var(--ink-2); border-radius: 7px; }
.controls button:hover { border-color: var(--muted); color: var(--ink); }
.controls button[aria-pressed="true"] { background: var(--accent);
                                        border-color: var(--accent); color: #fff; }
.readout { font-size: 12px; color: var(--ink-2); font-variant-numeric: tabular-nums;
           min-height: 18px; margin-left: auto; }
.readout b { color: var(--ink); font-weight: 600; }
canvas { width: 100%; height: 400px; display: block; }
"""


# --------------------------------------------------------------------------
# chart
# --------------------------------------------------------------------------


def price_chart_png(ev: EvidenceStore) -> str | None:
    """5-year price + volume, returned as a base64 data URI.

    On page one because it is the fastest way for a reader to sanity-check
    everything else on the page (doc 1 §08).
    """
    if ev.price is None or not ev.price.bars:
        return None

    dates = [b.date for b in ev.price.bars]
    closes = [b.close for b in ev.price.bars]
    volumes = [b.volume for b in ev.price.bars]

    fig, (ax_price, ax_vol) = plt.subplots(
        2, 1, figsize=(10, 5), sharex=True, height_ratios=[3, 1], constrained_layout=True
    )
    # Same tokens as the CSS, because this image lands on the same dark card.
    # A default-white matplotlib figure on that surface is a lightbox in the
    # middle of the page — and it is the *fallback*, so it is exactly the
    # rendering nobody would notice was broken.
    fig.patch.set_facecolor(SURFACE)
    ax_price.plot(dates, closes, linewidth=1.3, color=ACCENT)
    ax_price.set_ylabel(f"Close ({ev.instrument.currency})")
    ax_vol.fill_between(dates, volumes, color=ACCENT, alpha=0.30)
    ax_vol.set_ylabel("Volume")
    for ax in (ax_price, ax_vol):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRIDLINE, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRIDLINE)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.yaxis.label.set_color(MUTED)
        ax.yaxis.label.set_size(9)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


#: Lookback windows the reader can select, longest last. Each is offered only if
#: the stored series can actually fill it — a button that yields an empty chart
#: is the interactive version of a blank section (doc 5 §02).
_RANGES: list[tuple[str, int]] = [
    ("1M", 30),
    ("3M", 91),
    ("6M", 182),
    ("1Y", 365),
    ("3Y", 1095),
    ("5Y", 1825),
]

_PERIODS: list[tuple[str, str]] = [("1d", "Day"), ("1w", "Week"), ("1mo", "Month")]


def chart_data(ev: EvidenceStore) -> dict[str, object]:
    """Everything the interactive chart needs, ready for `json.dumps`.

    All three candle periods are embedded rather than one, because the switch
    has to work on a file with no server behind it. That costs less than it
    sounds: the three series together are smaller than the fallback PNG, since
    weekly and monthly are ~20% and ~5% of daily's length.

    The aggregation itself is `compute.candles.resample` — this module does no
    arithmetic (doc 3 S2), and "which day does a weekly candle belong to" is
    exactly the kind of question that deserves a test rather than a comment.
    """
    assert ev.price is not None
    bars = ev.price.bars
    span = (bars[-1].date - bars[0].date).days

    return {
        "series": {
            period: [
                [
                    b.date.isoformat(),
                    round(b.open, 2),
                    round(b.high, 2),
                    round(b.low, 2),
                    round(b.close, 2),
                    round(b.volume),
                ]
                for b in candles.resample(bars, period)  # type: ignore[arg-type]
            ]
            for period, _ in _PERIODS
        },
        # Max is always offered; a fixed window only if the history reaches it.
        "ranges": [{"label": lbl, "days": d} for lbl, d in _RANGES if d <= span] + [
            {"label": "Max", "days": 0}
        ],
        "currency": ev.instrument.currency,
        # A year of daily candles reads well and still shows the last few weeks
        # in detail; five years of dailies is 1250 candles in 900px.
        "range": "1Y" if span >= 365 else "Max",
        "period": "1d",
    }


def _chart_block(ev: EvidenceStore, png: str) -> str:
    """Controls + canvas, with the static PNG left in the markup as the default.

    The fallback is not belt-and-braces. WeasyPrint (the optional PDF path) does
    not run JavaScript, and neither does a reader who has it disabled — both get
    the PNG that is already there, because the script *removes* it rather than
    the markup omitting it. Nothing renders blank if the script never runs.
    """
    payload = chart_data(ev)
    data = json.dumps(payload, separators=(",", ":"))
    ranges = "".join(
        f'<button type="button" data-range="{escape(r["label"])}">{escape(r["label"])}</button>'
        for r in payload["ranges"]  # type: ignore[union-attr]
    )
    periods = "".join(
        f'<button type="button" data-period="{p}">{escape(label)}</button>' for p, label in _PERIODS
    )
    return f"""<div class="chart">
<div class="controls" id="chart-controls" hidden>
  <span class="lbl">Range</span><span class="set" id="range-set">{ranges}</span>
  <span class="lbl">Candles</span><span class="set" id="period-set">{periods}</span>
  <span class="readout" id="chart-readout"></span>
</div>
<canvas id="chart" hidden></canvas>
<img id="chart-png" src="{png}" alt="5-year price and volume"/>
<script id="chart-data" type="application/json">{data}</script>
</div>"""


#: The chart's behaviour, not its data. Everything it draws comes from the JSON
#: block written above — it filters by date and scales to pixels, and does no
#: arithmetic the report is not allowed to do (doc 3 S2): the candle
#: aggregation happened in `compute/candles.py`, under test, before this ran.
CHART_JS = """
(function () {
  var node = document.getElementById('chart-data');
  var canvas = document.getElementById('chart');
  if (!node || !canvas || !canvas.getContext) return;

  // Parse BEFORE touching the DOM, and keep it that way. A malformed payload
  // throws here, which aborts this function with the static PNG still in the
  // page — the reader loses interactivity, not the chart. Hoisting the removal
  // above this line would turn a bad payload into a blank section.
  var data = JSON.parse(node.textContent);
  var ctx = canvas.getContext('2d');
  var controls = document.getElementById('chart-controls');
  var readout = document.getElementById('chart-readout');
  var png = document.getElementById('chart-png');
  var period = data.period, range = data.range;
  var PAD = { l: 58, r: 10, t: 8, b: 22 };
  // Measured, not picked. The finance-default green/red fails CVD separation
  // outright (deutan deltaE 4.1 — below even the 6-8 band that a secondary
  // encoding may rescue). Aqua/red scores 6.5, inside that band, and the first
  // draft used it on the strength of the hollow up-candle as the second
  // channel. Screenshotting the default view killed that: at 1Y of dailies a
  // body is ~4px wide, so a 1.4px outline each side leaves barely a pixel of
  // interior and the candle reads solid. An encoding that disappears at the
  // DEFAULT density is not an encoding. Aqua/orange passes on colour alone
  // (deutan 9.4, normal-vision 26.5, both clear of the surface at 3:1), so the
  // hollow body is now reinforcement where it fits rather than a load-bearing
  // excuse for a weaker pair.
  var UP = '#199e70', DOWN = '#d95926';
  var SURFACE = '#1a1a19', GRID = '#2c2c2a', AXIS = '#898781';

  // The script is running, so the interactive chart supersedes the static one.
  // Removal happens HERE rather than the markup omitting it, so a reader with
  // no JS — and WeasyPrint, which has none — still sees a chart.
  if (png) png.remove();
  canvas.hidden = false;
  controls.hidden = false;

  function num(v) { return v.toLocaleString(undefined, { maximumFractionDigits: 2 }); }

  function vol(v) {
    if (v >= 1e9) return (v / 1e9).toFixed(2) + 'B';
    if (v >= 1e6) return (v / 1e6).toFixed(2) + 'M';
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'K';
    return String(v);
  }

  function rows() {
    var all = data.series[period];
    var win = 0;
    data.ranges.forEach(function (r) { if (r.label === range) win = r.days; });
    if (!win || !all.length) return all;
    var cut = Date.parse(all[all.length - 1][0]) - win * 86400000;
    var out = all.filter(function (r) { return Date.parse(r[0]) >= cut; });
    // A month of monthly candles is one candle. That is the truth about the
    // selection, but a single-candle chart reads as broken, so widen to two.
    return out.length >= 2 ? out : all.slice(-2);
  }

  function label(iso, wide) {
    var d = new Date(iso);
    return wide ? d.toLocaleDateString(undefined, { month: 'short', year: '2-digit' })
                : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
  }

  function draw() {
    var r = rows();
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!r.length) return;

    var iw = w - PAD.l - PAD.r, ih = h - PAD.t - PAD.b;
    // 20px between the panes, not 8: the price axis prints its minimum at the
    // bottom of the upper pane and the volume axis its maximum at the top of
    // the lower one, so a tight gap sets two numbers almost touching.
    var gap = 20;
    var ph = ih * 0.72, vy = PAD.t + ph + gap, vh = ih - ph - gap;
    var hi = -Infinity, lo = Infinity, vmax = 0;
    r.forEach(function (b) {
      if (b[2] > hi) hi = b[2];
      if (b[3] < lo) lo = b[3];
      if (b[5] > vmax) vmax = b[5];
    });
    var pad = (hi - lo) * 0.06 || 1;
    hi += pad; lo -= pad;

    var step = iw / r.length;
    var bw = Math.max(1, Math.min(16, step * 0.7));
    var x = function (i) { return PAD.l + (i + 0.5) * step; };
    var y = function (p) { return PAD.t + (hi - p) / (hi - lo) * ph; };

    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;
    for (var g = 0; g <= 4; g++) {
      var p = lo + (hi - lo) * g / 4, gy = Math.round(y(p)) + 0.5;
      ctx.strokeStyle = GRID;
      ctx.beginPath();
      ctx.moveTo(PAD.l, gy);
      ctx.lineTo(PAD.l + iw, gy);
      ctx.stroke();
      ctx.fillStyle = AXIS;
      ctx.fillText(num(p), PAD.l - 6, gy);
    }
    ctx.fillText(vol(vmax), PAD.l - 6, vy + 6);

    r.forEach(function (b, i) {
      var up = b[4] >= b[1];
      var colour = up ? UP : DOWN;
      var cx = Math.round(x(i)) + 0.5;
      ctx.strokeStyle = colour;
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.moveTo(cx, y(b[2]));
      ctx.lineTo(cx, y(b[3]));
      ctx.stroke();

      var top = y(Math.max(b[1], b[4])), bot = y(Math.min(b[1], b[4]));
      var bh = Math.max(1, bot - top);
      if (up && bw >= 3 && bh >= 3) {
        // Hollow up-candle: the shape channel. Filled with the surface colour
        // first so the wick does not show through the body. Below 3px there is
        // no room for an outline, so dense views (Max at daily) fall back to
        // solid and lean on colour alone — at 0.7px per candle the reader is
        // seeing a price band, not individual candles, and should switch
        // period anyway.
        ctx.fillStyle = SURFACE;
        ctx.fillRect(cx - bw / 2, top, bw, bh);
        ctx.lineWidth = 1.4;
        ctx.strokeRect(cx - bw / 2 + 0.7, top + 0.7, bw - 1.4, bh - 1.4);
        ctx.lineWidth = 1;
      } else {
        ctx.fillRect(cx - bw / 2, top, bw, bh);
      }

      var bar = vmax ? (b[5] / vmax) * vh : 0;
      ctx.fillStyle = up ? 'rgba(25,158,112,.55)' : 'rgba(217,89,38,.55)';
      ctx.fillRect(cx - bw / 2, vy + vh - bar, bw, bar);
    });

    var wide = period === '1mo' || r.length > 200;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = AXIS;
    var every = Math.max(1, Math.round(r.length / 6));
    for (var i = 0; i < r.length; i += every) {
      ctx.fillText(label(r[i][0], wide), x(i), PAD.t + ih + 5);
    }
  }

  function show(b) {
    if (!b) { readout.textContent = ''; return; }
    readout.innerHTML = b[0] + '&nbsp; O <b>' + num(b[1]) + '</b> H <b>' + num(b[2]) +
      '</b> L <b>' + num(b[3]) + '</b> C <b>' + num(b[4]) + '</b> Vol <b>' + vol(b[5]) + '</b>';
  }

  canvas.addEventListener('mousemove', function (e) {
    var r = rows();
    if (!r.length) return;
    var box = canvas.getBoundingClientRect();
    var iw = canvas.clientWidth - PAD.l - PAD.r;
    var i = Math.floor((e.clientX - box.left - PAD.l) / (iw / r.length));
    show(r[Math.max(0, Math.min(r.length - 1, i))]);
  });
  canvas.addEventListener('mouseleave', function () { show(null); });

  function mark() {
    controls.querySelectorAll('button').forEach(function (b) {
      var on = b.dataset.range === range || b.dataset.period === period;
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  controls.addEventListener('click', function (e) {
    var b = e.target.closest ? e.target.closest('button') : null;
    if (!b) return;
    if (b.dataset.range) range = b.dataset.range;
    if (b.dataset.period) period = b.dataset.period;
    mark();
    draw();
    show(null);
  });

  window.addEventListener('resize', draw);
  mark();
  draw();
})();
"""


# --------------------------------------------------------------------------
# section scaffolding — doc 5 §02
# --------------------------------------------------------------------------


def _section(ev: EvidenceStore, dimension: str, body: str) -> str:
    """Wrap a body in a header carrying its freshness state.

    `body` may be empty — that is the no-data case, and it still renders as a
    section with an explanation rather than vanishing.
    """
    status = ev.status(dimension)
    glyph, label = _BADGE[status.state]
    # the CSS class comes from the enum value, not the human label — deriving it
    # from the label turns "no data" into ".nodata" and silently loses the style
    css_class = status.state.value
    title = escape(_TITLES.get(dimension, dimension))

    age = ""
    if status.as_of is not None:
        age = f" · as of {status.as_of}"
        if status.state is Freshness.STALE and status.age_days is not None:
            age += f" · ~{status.age_days} days old"

    if not body.strip():
        note = escape(status.note or "no data available")
        body = f'<p class="empty">{note}</p>'

    return (
        f'<section class="dim"><h2>{title}<span class="badge {css_class}">'
        f"{glyph} {label}{escape(age)}</span></h2>\n{body}</section>"
    )


#: Metrics stored as a 0..1 fraction, which the reader wants as 0..100 with a
#: percent sign. Scaling happens HERE, at the point of display, and never in the
#: store: `guardrails` verifies the model's prose against the stored `Datum`
#: values, so rescaling those would silently break the fact-check.
PERCENT_FRACTION: frozenset[str] = frozenset(
    {"roe", "profit_margin", "operating_margin", "revenue_growth", "earnings_growth"}
)

#: Metrics the provider ALREADY gives on a 0..100 scale. Keeping the two sets
#: apart is not fussiness — `dividendYield` arrives as 0.46 meaning 0.46%, and
#: treating it like `profitMargins` (0.066 meaning 6.6%) would report
#: RELIANCE's dividend yield as 46%. Verified against the live provider rather
#: than assumed, because the two look identical in a debugger.
PERCENT_SCALED: frozenset[str] = frozenset(
    {"dividend_yield", "debt_to_equity", "week52_position", "insider_pct", "institutional_pct"}
)


def _fmt_metric(key: str, value: float | None) -> str:
    """Format one metric for display, in the units a reader expects.

    Note what is NOT here: `rsi_14` and `week52_position` are both 0..100, but
    only the second is a percentage. RSI is an index — "70% relative strength"
    is not a thing anyone says — so it keeps the plain format.
    """
    if value is None:
        return "—"
    if key in PERCENT_FRACTION:
        return f"{value * 100:,.2f}%"
    if key in PERCENT_SCALED:
        return f"{value:,.2f}%"
    return _fmt(value)


def _fmt(value: float | None) -> str:
    if value is None:
        return "—"
    if abs(value) >= 1_000_000:
        return f"{value:,.0f}"
    if abs(value) >= 100:
        return f"{value:,.1f}"
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def _cells(items: dict[str, float | None]) -> str:
    """A grid of stat tiles, each carrying its own explanation as a tooltip.

    Every tile the reader can hover explains itself, so no section needs a
    glossary under it. The `data-tip` attribute is the styled hover tooltip in
    the CSS — the same answer a `title` attribute would give, without relying on
    the browser's slow native one, and it works for composite tiles ("valuation
    sub-score", "target mean") that are not producer keys.
    """
    if not items:
        return ""
    cells = ""
    for key, value in items.items():
        note = GLOSSARY.get(key)
        tip = f' data-tip="{escape(note)}"' if note else ""
        cells += (
            f'<div class="cell"{tip}><div class="k">{escape(key)}</div>'
            f'<div class="v">{_fmt_metric(key, value)}</div></div>'
        )
    return f'<div class="grid">{cells}</div>'


def _ownership_block(ev: EvidenceStore) -> str:
    """Holding levels, their change, and a plain statement of what this is not.

    The caveat is not a disclaimer bolted on — it is the finding. A reader who
    takes `insider_pct` for promoter holding read from a filing would draw
    conclusions the data cannot support, so the section says what the number is,
    what it is near, and what nobody has checked.
    """
    own = ev.ownership
    if own is None or not own.holdings:
        return ""

    body = _cells({name: d.value for name, d in sorted(own.holdings.items())})

    if own.deltas:
        moves = " · ".join(
            f"{escape(name)} {delta:+.1f} pp" for name, delta in sorted(own.deltas.items())
        )
        body += f'<p class="sub">Change since {own.previous_as_of}: {moves}</p>'
    else:
        body += (
            '<p class="sub">No change to report yet: a delta needs an earlier '
            "snapshot at least a month back, and these are recorded as runs "
            "happen. Run this ticker again next month.</p>"
        )

    pledge = (
        "Promoter pledge data was checked."
        if own.pledge_checked
        else "<strong>Pledge was not checked.</strong> No configured source carries it, so "
        "the <code>promoter_pledge_spike</code> red flag in scoring.yaml did not run — "
        "which is different from it running and finding nothing."
    )
    body += (
        f'<div class="warn">These are the market data provider\'s holding '
        "percentages, not an Indian shareholding-pattern filing. For a company with a "
        "promoter group the insider figure lands near the promoter stake; for one "
        "without a promoter it is legitimately small and does not mean anyone sold. "
        f"{pledge}<br/><br/>This dimension carries 10 of the rubric's 100 weight points "
        "and is <strong>not scored</strong> — those points were assigned for pledge and "
        "promoter-exit movements from filings, which a holding level cannot answer. The "
        "weight renormalises out and caps achievable confidence at 90%.</div>"
    )
    return body


def _peer_table(rows: list[PeerRow]) -> str:
    if not rows:
        return ""
    # `build_table` deliberately spans every metric so the rows stay aligned and
    # a missing value is a visible None. Dropping the columns where NOBODY has
    # data is a rendering decision, so it belongs here and not in compute/ —
    # a column of ten dashes is noise, not honesty.
    metrics = [m for m in rows[0].metrics if any(r.metrics.get(m) is not None for r in rows)]
    head = "".join(f"<th>{escape(m)}</th>" for m in metrics)
    body = ""
    for row in rows:
        cls = ' class="target"' if row.is_target else ""
        label = escape(row.name or row.symbol)
        cols = ""
        for m in metrics:
            val = _fmt_metric(m, row.metrics.get(m))
            if row.is_target and m in row.percentiles:
                val += f" <small>({row.percentiles[m]:.0f}%ile)</small>"
            cols += f"<td>{val}</td>"
        body += f"<tr{cls}><td>{label}</td>{cols}</tr>"
    return f"<table><thead><tr><th>Company</th>{head}</tr></thead><tbody>{body}</tbody></table>"


def _verdict_block(verdict: Verdict) -> str:
    """The band, and the sub-scores that produced it.

    doc 2 C10: the rubric weights are an opinion, so surface them — every
    dimension shows its 0-100 sub-score *and* the renormalised weight it carried,
    which is what makes "why 7" answerable without reading scoring.py.
    """
    score = verdict.score
    rows = ""
    for dimension, value in sorted(score.subs.items(), key=lambda kv: -kv[1]):
        css = "low" if value < 34 else ("mid" if value < 67 else "")
        weight = score.weights_used.get(dimension, 0.0)
        note = escape(DIMENSION_NOTES.get(dimension, ""))
        tip = f' data-tip="{note}"' if note else ""
        rows += (
            f"<div{tip}>{escape(dimension)}</div>"
            f'<div class="bar"><span class="{css}" style="width:{value:.0f}%"></span></div>'
            # the sub-score in figures as well as in bar length: a bar answers
            # "which dimension is dragging" at a glance, and the number answers
            # "by how much" without measuring pixels against a 100% track
            f'<div class="val">{value:.0f}</div>'
            f'<div class="wt">{weight:.0f}%</div>'
        )

    notes: list[str] = [f"weighted base {score.base:.1f}/100"]
    if score.adjustment:
        reason = score.adjustment_reason or "no reason given"
        notes.append(f"model nudge {score.adjustment:+g} ({escape(reason)})")
    if score.overrides_applied:
        notes.append("overrides: " + escape(", ".join(score.overrides_applied)))
    missing = [d for d in DIMENSIONS if d not in score.subs and d != "price"]
    if missing:
        notes.append("excluded (no data): " + escape(", ".join(missing)))

    # The band explains its own construction on hover; each dimension row above
    # explains itself the same way. No block under the verdict — the reader who
    # does not care about the rubric is not forced past a legend about it.
    how = (
        "Each dimension is scored 0-100 from the evidence and multiplied by the "
        "weight beside it. Weights are renormalised over the dimensions that had "
        "data, so a missing one is excluded rather than counted as zero. The sum "
        "is banded 1-10; a language model may move the band by at most one, with "
        "a stated reason, and only if every figure in its prose traced to evidence."
    )
    band = (
        f'<div class="band" data-tip="{escape(how)}">{score.band}<small>/10</small></div>'
    )

    return (
        f'<div class="verdict">{band}<div class="bars">{rows}</div></div>'
        f'<p class="sub">{" · ".join(notes)}</p>'
    )


def _claim(text: str, cites: list[str]) -> str:
    tail = f'<div class="cites">{escape(" · ".join(cites))}</div>' if cites else ""
    return f"{escape(text)}{tail}"


def _narrative_block(verdict: Verdict) -> str:
    """The model's prose, with every claim's evidence keys printed under it.

    Printing the citations is not decoration — it is the reader's half of the
    fact-check. `guardrails` verifies the numbers against these keys; showing
    them means a human can spot-check the same way.
    """
    narrative = verdict.narrative
    if narrative is None:
        return ""
    parts = [f"<blockquote>{_claim(narrative.thesis.text, narrative.thesis.cites)}</blockquote>"]
    for title, claims in (("Bull case", narrative.bull), ("Bear case", narrative.bear)):
        if claims:
            items = "".join(f"<li>{_claim(c.text, c.cites)}</li>" for c in claims)
            parts.append(f"<h3>{title}</h3><ul class='claims'>{items}</ul>")
    if narrative.risks:
        items = "".join(f"<li>{escape(r)}</li>" for r in narrative.risks)
        parts.append(f"<h3>Risks</h3><ul class='claims'>{items}</ul>")
    return "".join(parts)


def _quarters_table(quarters: list[QuarterFacts]) -> str:
    if not quarters:
        return ""
    rows = ""
    for q in quarters:
        guidance = escape(q.guidance) if q.guidance else "—"
        rows += (
            f"<tr><td>{escape(q.period)}</td><td>{_fmt(q.revenue)}</td>"
            f"<td>{_fmt(q.margin_pct)}</td><td>{_fmt(q.eps)}</td>"
            f'<td style="text-align:left">{guidance}</td></tr>'
        )
    return (
        "<table><thead><tr><th>Period</th><th>Revenue</th><th>Margin %</th>"
        f"<th>EPS</th><th>Guidance</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def _news_block(ev: EvidenceStore) -> str:
    """Headlines always; sentiment only if a model actually labelled them.

    The two are separable on purpose — stored articles with no sentiment is a
    real state (no key configured, or the call failed), and it renders as
    headlines rather than as nothing.
    """
    if not ev.news:
        return ""
    summary: NewsSummary | None = ev.news_summary
    head = ""
    if summary is not None:
        head = _cells(
            {"sentiment (-1..1)": summary.score, "articles labelled": len(summary.labels)}
        )
        if summary.summary:
            head += f"<blockquote>{escape(summary.summary)}</blockquote>"
        if summary.themes:
            head += f'<p class="sub">themes: {escape(", ".join(summary.themes))}</p>'

    labels = {label.url: label for label in (summary.labels if summary else [])}
    rows = ""
    for item in ev.news[:15]:
        label = labels.get(item.url)
        tag = (
            f'<span class="sent {label.sentiment}">{label.sentiment}</span>'
            if label is not None
            else '<span class="sent neutral">unlabelled</span>'
        )
        official = " <strong>[official]</strong>" if item.is_official else ""
        rows += (
            f'<tr><td style="text-align:left">'
            f'<a href="{escape(item.url)}">{escape(item.headline)}</a>{official}</td>'
            f"<td>{item.published_at.date()}</td><td>{tag}</td></tr>"
        )
    table = (
        "<table><thead><tr><th>Headline</th><th>Published</th><th>Sentiment</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>"
    )
    return head + table


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------


def render_html(
    ev: EvidenceStore, *, confidence: float | None = None, verdict: Verdict | None = None
) -> str:
    inst = ev.instrument
    name = escape(str(inst.meta.get("longName") or inst.symbol))

    sections: list[str] = []

    chart = price_chart_png(ev)
    latest = ev.price.latest if ev.price else None
    price_body = ""
    if latest is not None:
        price_body += _cells(
            {
                "last close": latest.close,
                "day high": latest.high,
                "day low": latest.low,
                "volume": latest.volume,
            }
        )
    if chart:
        price_body += _chart_block(ev, chart)
    sections.append(_section(ev, "price", price_body))

    sections.append(
        _section(ev, "technicals", _cells({k: d.value for k, d in sorted(ev.technicals.items())}))
    )
    sections.append(
        _section(
            ev, "fundamentals", _cells({k: d.value for k, d in sorted(ev.fundamentals.items())})
        )
    )

    consensus_body = ""
    if ev.consensus is not None:
        consensus_body = _cells(
            {
                "analysts": float(ev.consensus.analyst_count)
                if ev.consensus.analyst_count is not None
                else None,
                "target mean": ev.consensus.target_mean.value if ev.consensus.target_mean else None,
                "target median": ev.consensus.target_median.value
                if ev.consensus.target_median
                else None,
                "rating (1=buy)": ev.consensus.recommendation_mean.value
                if ev.consensus.recommendation_mean
                else None,
            }
        )
    sections.append(_section(ev, "consensus", consensus_body))
    sections.append(_section(ev, "peers", _peer_table(ev.peers)))

    # Valuation has no block of its own: it is a sub-score over the ratios
    # already shown above, so the section states that rather than repeating them.
    valuation_body = ""
    if verdict is not None and "valuation" in verdict.score.subs:
        valuation_body = _cells(
            {
                "valuation sub-score": verdict.score.subs["valuation"],
                "pe": ev.fundamentals["pe"].value if "pe" in ev.fundamentals else None,
                "pb": ev.fundamentals["pb"].value if "pb" in ev.fundamentals else None,
                "ev/ebitda": (
                    ev.fundamentals["ev_ebitda"].value if "ev_ebitda" in ev.fundamentals else None
                ),
            }
        )
        valuation_body += (
            '<p class="sub">Scored against absolute bands in scoring.yaml, deliberately '
            "independent of the peer table above.</p>"
        )
    sections.append(_section(ev, "valuation", valuation_body))
    sections.append(_section(ev, "results", _quarters_table(ev.quarters)))
    sections.append(_section(ev, "news", _news_block(ev)))
    sections.append(_section(ev, "ownership_flows", _ownership_block(ev)))

    assert {d for d in DIMENSIONS} == set(_TITLES), "every dimension needs a title"

    warn = ""
    if ev.degraded:
        items = "".join(f"<li>{escape(d)}</li>" for d in ev.degraded)
        warn = f"<div class='warn'><strong>Degraded dimensions</strong><ul>{items}</ul></div>"

    # doc 2 C11: a flagged figure must never ship silently. It ships loudly.
    alarm = ""
    if verdict is not None and verdict.flagged:
        items = "".join(f"<li>{escape(f)}</li>" for f in verdict.flagged)
        alarm = (
            "<div class='alarm'><strong>Fact-check flagged the narrative below</strong>"
            f"<ul>{items}</ul>Treat the prose as unverified where these appear.</div>"
        )

    head = ""
    if verdict is not None:
        head = _verdict_block(verdict) + alarm + _narrative_block(verdict)
        if verdict.narrative is None:
            head += (
                "<p class='sub'>No narrative: the reasoning plane produced nothing for "
                "this run. The band above is pure arithmetic.</p>"
            )

    conf = f" · confidence {confidence:.0%}" if confidence is not None else ""

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>StockScore — {escape(inst.symbol)}</title><style>{CSS}</style></head>
<body>
<h1>{name}</h1>
<p class="sub">{escape(inst.symbol)} · {escape(inst.market)} · {escape(str(inst.asset_class))}
 · run {ev.run_date}{escape(conf)}</p>
{warn}
{head}
{"".join(sections)}
<p class="foot">
Every figure on this page was fetched or computed by code and carries a source
and an as-of date. The prose is written by a language model over those figures
only; each claim lists the evidence keys it rests on, and any number that did not
trace back is flagged above rather than removed.<br/>
The band comes from a weighted rubric in <code>scoring.yaml</code>; the model may
move it by at most one, with a stated reason.<br/>
Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} · informational only, not investment advice.
</p>
{f"<script>{CHART_JS}</script>" if chart else ""}
</body></html>"""


def save(
    ev: EvidenceStore,
    out_dir: Path,
    *,
    confidence: float | None = None,
    verdict: Verdict | None = None,
) -> Path:
    """Write the HTML report and, if WeasyPrint is installed, a PDF beside it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{report_stem(ev.instrument.symbol)}_{ev.run_date}"
    html_path = out_dir / f"{stem}.html"
    html_path.write_text(render_html(ev, confidence=confidence, verdict=verdict), encoding="utf-8")

    try:
        from weasyprint import HTML
    except ImportError:
        return html_path

    HTML(string=html_path.read_text(encoding="utf-8")).write_pdf(out_dir / f"{stem}.pdf")
    return html_path
