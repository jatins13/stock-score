"""The interactive chart's data contract.

The drawing is JavaScript and out of pytest's reach; what is in reach — and
what actually breaks — is the payload it draws from and the fallback it
replaces. Both are asserted here.
"""

import json
import re
from datetime import date, timedelta

from stockscore import report
from stockscore.evidence import EvidenceStore, PriceBar, PriceBlock, Provenance
from stockscore.instrument import equity

TODAY = date(2026, 8, 17)


def store(days: int) -> EvidenceStore:
    """`days` business-ish days of bars ending today, enough to size the range
    buttons against."""
    bars = [
        PriceBar(
            date=TODAY - timedelta(days=i),
            open=100.0,
            high=104.0,
            low=98.0,
            close=102.0,
            volume=1_000.0,
        )
        for i in range(days, -1, -1)
    ]
    return EvidenceStore(
        instrument=equity("RELIANCE.NS"),
        run_date=TODAY,
        price=PriceBlock(bars=bars, prov=Provenance(source="yfinance", as_of=TODAY)),
    )


def payload(html: str) -> dict:
    block = re.search(r'<script id="chart-data" type="application/json">(.*?)</script>', html, re.S)
    assert block is not None, "the chart payload must be embedded in the report"
    return json.loads(block.group(1))


# -- the payload -----------------------------------------------------------


def test_every_period_the_selector_offers_is_in_the_payload():
    """The file has no server behind it, so a period that is not embedded is a
    button that cannot work."""
    data = report.chart_data(store(400))

    assert set(data["series"]) == {"1d", "1w", "1mo"}


def test_longer_candles_thin_the_series():
    data = report.chart_data(store(400))

    assert len(data["series"]["1d"]) > len(data["series"]["1w"]) > len(data["series"]["1mo"])


def test_ranges_are_bounded_by_the_history_actually_stored():
    """A button that yields an empty chart is the interactive form of a blank
    section, which doc 5 §02 forbids."""
    labels = [r["label"] for r in report.chart_data(store(200))["ranges"]]

    assert labels == ["1M", "3M", "6M", "Max"]  # no 1Y: only ~7 months exist


def test_five_years_of_history_offers_every_range():
    labels = [r["label"] for r in report.chart_data(store(1834))["ranges"]]

    assert labels == ["1M", "3M", "6M", "1Y", "3Y", "5Y", "Max"]


def test_max_is_always_offered_even_on_a_stub_series():
    labels = [r["label"] for r in report.chart_data(store(3))["ranges"]]

    assert labels == ["Max"]


def test_the_default_range_is_one_the_data_can_fill():
    assert report.chart_data(store(1834))["range"] == "1Y"
    assert report.chart_data(store(3))["range"] == "Max"  # never a range with no button


def test_ohlcv_reaches_the_browser_in_order():
    row = report.chart_data(store(10))["series"]["1d"][0]

    assert row == ["2026-08-07", 100.0, 104.0, 98.0, 102.0, 1000]


def test_the_payload_is_valid_json_inside_the_page():
    """A malformed payload is not catastrophic — `JSON.parse` runs before the
    script removes the static PNG, so the reader falls back to it rather than
    losing the chart — but it does cost the interactivity this commit adds."""
    data = payload(report.render_html(store(400)))

    assert data["currency"] == "INR"
    assert len(data["series"]["1d"]) == 401


def test_the_payload_is_parsed_before_the_fallback_is_removed():
    """Ordering, not decoration: reversing these two lines turns a bad payload
    into a blank section instead of a static chart."""
    js = report.CHART_JS

    assert js.index("JSON.parse") < js.index("png.remove()")


# -- what happens when the script does not run -----------------------------


def test_the_static_png_is_in_the_markup_not_added_by_script():
    """WeasyPrint runs no JavaScript, and neither does a reader with it
    disabled. Both must still see a chart, so the PNG ships in the markup and
    the script removes it — never the other way round."""
    html = report.render_html(store(400))

    assert 'id="chart-png"' in html
    assert "data:image/png;base64," in html
    assert "png.remove()" in report.CHART_JS


def test_the_controls_start_hidden_so_they_never_show_without_their_script():
    html = report.render_html(store(400))

    assert re.search(r'<div class="controls" id="chart-controls" hidden>', html)
    assert '<canvas id="chart" hidden>' in html


def test_the_stylesheet_does_not_defeat_the_hidden_attribute():
    """`hidden` is only `display:none` from the UA stylesheet, so any class rule
    setting display outranks it — and the chart sets `display:flex` on
    `.controls` and `display:block` on `canvas`. Without an explicit override the
    no-JS reader gets dead buttons above an empty canvas, and no assertion about
    the MARKUP can catch it: the attribute is present and correct either way.
    Found by screenshotting the page with the script stripped."""
    css = report.CSS

    assert "[hidden] { display: none !important; }" in css
    # the rules that make the override necessary — if these ever stop setting
    # display, this test should be revisited rather than silently kept
    assert ".controls { display: flex" in css
    assert "display: block" in css.split("canvas {")[1].split("}")[0]


def test_no_price_block_means_no_chart_and_no_script():
    """A run with no bars must not ship a script that reads a payload which is
    not there."""
    bare = EvidenceStore(instrument=equity("RELIANCE.NS"), run_date=TODAY)

    html = report.render_html(bare)

    assert "chart-data" not in html
    assert report.CHART_JS not in html
