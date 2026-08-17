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
from datetime import datetime
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no GUI backend on a server or in a cron
import matplotlib.pyplot as plt

from stockscore.evidence import DIMENSIONS, EvidenceStore, Freshness, PeerRow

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

CSS = """
:root { --fresh:#1a7f37; --stale:#9a6700; --missing:#6e7781; --line:#d8dee4; }
* { box-sizing: border-box; }
body { font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       margin: 0; padding: 32px; color: #1f2328; max-width: 900px; }
h1 { font-size: 26px; margin: 0 0 2px; }
h2 { font-size: 15px; text-transform: uppercase; letter-spacing: .06em;
     margin: 32px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--line); }
.sub { color: #656d76; margin: 0 0 24px; }
.badge { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 10px;
         margin-left: 10px; vertical-align: middle; }
.badge.fresh   { color: var(--fresh);   background: #dafbe1; }
.badge.stale   { color: var(--stale);   background: #fff8c5; }
.badge.missing { color: var(--missing); background: #f0f2f4; }
.empty { color: var(--missing); font-style: italic; padding: 8px 0; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: right; padding: 7px 10px; border-bottom: 1px solid var(--line); }
th:first-child, td:first-child { text-align: left; }
th { font-weight: 600; color: #656d76; font-size: 12px; text-transform: uppercase; }
tr.target { background: #f6f8fa; font-weight: 600; }
img { width: 100%; border: 1px solid var(--line); border-radius: 6px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 10px; }
.cell { border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; }
.cell .k { font-size: 11px; color: #656d76; text-transform: uppercase; }
.cell .v { font-size: 18px; font-variant-numeric: tabular-nums; }
.foot { margin-top: 40px; padding-top: 14px; border-top: 1px solid var(--line);
        color: #656d76; font-size: 12px; }
.warn { background: #fff8c5; border: 1px solid #d4a72c; border-radius: 6px;
        padding: 10px 14px; margin: 16px 0; font-size: 13px; }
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
    ax_price.plot(dates, closes, linewidth=1.2, color="#0969da")
    ax_price.set_ylabel(f"Close ({ev.instrument.currency})")
    ax_price.grid(alpha=0.25)
    ax_price.spines[["top", "right"]].set_visible(False)

    ax_vol.fill_between(dates, volumes, color="#8c959f", alpha=0.5)
    ax_vol.set_ylabel("Volume")
    ax_vol.grid(alpha=0.25)
    ax_vol.spines[["top", "right"]].set_visible(False)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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
        f'<h2>{title}<span class="badge {css_class}">'
        f"{glyph} {label}{escape(age)}</span></h2>\n{body}"
    )


def _fmt(value: float | None) -> str:
    if value is None:
        return "—"
    if abs(value) >= 1_000_000:
        return f"{value:,.0f}"
    if abs(value) >= 100:
        return f"{value:,.1f}"
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def _cells(items: dict[str, float | None]) -> str:
    if not items:
        return ""
    cells = "".join(
        f'<div class="cell"><div class="k">{escape(k)}</div><div class="v">{_fmt(v)}</div></div>'
        for k, v in items.items()
    )
    return f'<div class="grid">{cells}</div>'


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
            val = _fmt(row.metrics.get(m))
            if row.is_target and m in row.percentiles:
                val += f" <small>({row.percentiles[m]:.0f}%ile)</small>"
            cols += f"<td>{val}</td>"
        body += f"<tr{cls}><td>{label}</td>{cols}</tr>"
    return f"<table><thead><tr><th>Company</th>{head}</tr></thead><tbody>{body}</tbody></table>"


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------


def render_html(ev: EvidenceStore, *, confidence: float | None = None) -> str:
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
        price_body += f'<img src="{chart}" alt="5-year price and volume"/>'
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

    # Sections with no producer yet. They still render — that is the rule.
    for dim in ("valuation", "results", "news", "ownership_flows"):
        sections.append(_section(ev, dim, ""))

    assert {d for d in DIMENSIONS} == set(_TITLES), "every dimension needs a title"

    warn = ""
    if ev.degraded:
        items = "".join(f"<li>{escape(d)}</li>" for d in ev.degraded)
        warn = f"<div class='warn'><strong>Degraded dimensions</strong><ul>{items}</ul></div>"

    conf = f" · confidence {confidence:.0%}" if confidence is not None else ""

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>StockScore — {escape(inst.symbol)}</title><style>{CSS}</style></head>
<body>
<h1>{name}</h1>
<p class="sub">{escape(inst.symbol)} · {escape(inst.market)} · {escape(str(inst.asset_class))}
 · run {ev.run_date}{escape(conf)}</p>
{warn}
{"".join(sections)}
<p class="foot">
No score yet — build-plan Step 5 adds the rubric. Every number above is fetched
or computed; none is written by a language model.<br/>
Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} · informational only, not investment advice.
</p>
</body></html>"""


def save(ev: EvidenceStore, out_dir: Path, *, confidence: float | None = None) -> Path:
    """Write the HTML report and, if WeasyPrint is installed, a PDF beside it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{ev.instrument.symbol.replace('.', '_')}_{ev.run_date}"
    html_path = out_dir / f"{stem}.html"
    html_path.write_text(render_html(ev, confidence=confidence), encoding="utf-8")

    try:
        from weasyprint import HTML
    except ImportError:
        return html_path

    HTML(string=html_path.read_text(encoding="utf-8")).write_pdf(out_dir / f"{stem}.pdf")
    return html_path
