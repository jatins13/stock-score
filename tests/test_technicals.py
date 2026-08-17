"""Spec for `compute/technicals.py`.

Every expected value here is either analytically exact or derived by hand in a
comment. None of them came from running an implementation, so they cannot be
circular — if your code disagrees with a number here, one of you is wrong and
the derivation tells you which.

Run just this file:  ./venv/bin/pytest tests/test_technicals.py
"""

import math

import pandas as pd
import pytest

from stockscore.compute import technicals as t
from stockscore.evidence import Datum
from tests.conftest import make_frame

# --------------------------------------------------------------------------
# sma
# --------------------------------------------------------------------------


def test_sma_is_nan_until_the_window_is_full(ramp):
    out = t.sma(ramp, 3)
    assert math.isnan(out.iloc[0])
    assert math.isnan(out.iloc[1])
    # a 3-day average does not exist on day 2, and must not be invented


def test_sma_exact_values(ramp):
    # windows over [1,2,3,4,5]: (1+2+3)/3=2, (2+3+4)/3=3, (3+4+5)/3=4
    out = t.sma(ramp, 3)
    assert out.iloc[2] == pytest.approx(2.0)
    assert out.iloc[3] == pytest.approx(3.0)
    assert out.iloc[4] == pytest.approx(4.0)


def test_sma_preserves_index_and_length(ramp):
    out = t.sma(ramp, 3)
    assert len(out) == len(ramp)
    assert list(out.index) == list(ramp.index)


# --------------------------------------------------------------------------
# ema
# --------------------------------------------------------------------------


def test_ema_recursive_form_exact():
    # span=2 -> alpha = 2/(2+1) = 2/3, adjust=False
    #   e0 = 1
    #   e1 = 2/3*2 + 1/3*1     = 5/3     = 1.666667
    #   e2 = 2/3*3 + 1/3*(5/3) = 2 + 5/9 = 2.555556
    out = t.ema(pd.Series([1.0, 2.0, 3.0]), span=2)
    assert out.iloc[0] == pytest.approx(1.0)
    assert out.iloc[1] == pytest.approx(5 / 3)
    assert out.iloc[2] == pytest.approx(2.0 + 5 / 9)


def test_ema_of_a_constant_series_is_that_constant():
    out = t.ema(pd.Series([7.0] * 30), span=12)
    assert out.iloc[-1] == pytest.approx(7.0)


def test_ema_has_no_nan_warmup():
    # unlike sma, the recursive EMA is defined from the first observation
    out = t.ema(pd.Series([1.0, 2.0, 3.0]), span=10)
    assert not out.isna().any()


# --------------------------------------------------------------------------
# rsi — Wilder's, and the tests pin the smoother
# --------------------------------------------------------------------------


def test_rsi_unbroken_uptrend_is_exactly_100(up14):
    # avg_loss == 0 -> rs == inf -> RSI == 100. Must be 100.0, never NaN.
    assert t.rsi(up14, period=14).iloc[-1] == pytest.approx(100.0)


def test_rsi_unbroken_downtrend_is_exactly_zero():
    down = pd.Series([float(x) for x in range(114, 99, -1)])
    assert t.rsi(down, period=14).iloc[-1] == pytest.approx(0.0)


def test_rsi_one_down_day_after_fourteen_up_days(up14):
    # Wilder init over the first 14 deltas: avg_gain = 1, avg_loss = 0.
    # Step in a delta of -1 with n = 14:
    #   avg_gain = (1 * 13 + 0) / 14 = 13/14
    #   avg_loss = (0 * 13 + 1) / 14 =  1/14
    #   avg_gain + avg_loss = 1, and RSI = 100 * gain / (gain + loss)
    #   RSI = 100 * 13/14 = 92.857142857
    series = pd.concat([up14, pd.Series([113.0])], ignore_index=True)
    assert t.rsi(series, period=14).iloc[-1] == pytest.approx(92.857142857, abs=1e-6)


def test_rsi_uses_wilder_smoothing_not_a_rolling_mean(up14):
    # Two down days after the same 14 up days:
    #   avg_gain = (13/14 * 13) / 14 = 169/196
    #   avg_loss = ((1/14) * 13 + 1) / 14 = 27/196
    #   sum = 196/196 = 1  ->  RSI = 100 * 169/196 = 86.2244898
    #
    # This value is the whole point of the test. A SIMPLE rolling mean over the
    # last 14 deltas (12 gains, 2 losses) would give 100 * 12/14 = 85.714286.
    # An ewm(span=14) would give something else again. Only Wilder
    # (alpha = 1/14, adjust=False) produces 86.2245.
    series = pd.concat([up14, pd.Series([113.0, 112.0])], ignore_index=True)
    got = t.rsi(series, period=14).iloc[-1]
    assert got == pytest.approx(86.2244898, abs=1e-6)
    assert got != pytest.approx(85.714286, abs=1e-3), "this is the rolling-mean answer"


def test_rsi_stays_in_bounds(long_frame):
    out = t.rsi(long_frame["Close"]).dropna()
    assert len(out) > 0
    assert out.min() >= 0.0
    assert out.max() <= 100.0


# --------------------------------------------------------------------------
# macd
# --------------------------------------------------------------------------


def test_macd_is_built_from_your_own_ema(long_frame):
    close = long_frame["Close"]
    line, signal, hist = t.macd(close, fast=12, slow=26, signal=9)

    expected_line = t.ema(close, 12) - t.ema(close, 26)
    assert line.iloc[-1] == pytest.approx(expected_line.iloc[-1])
    assert signal.iloc[-1] == pytest.approx(t.ema(expected_line, 9).iloc[-1])
    assert hist.iloc[-1] == pytest.approx(line.iloc[-1] - signal.iloc[-1])


def test_macd_of_a_flat_series_is_zero():
    line, signal, hist = t.macd(pd.Series([50.0] * 100))
    assert line.iloc[-1] == pytest.approx(0.0)
    assert signal.iloc[-1] == pytest.approx(0.0)
    assert hist.iloc[-1] == pytest.approx(0.0)


def test_macd_returns_three_series_in_order(long_frame):
    out = t.macd(long_frame["Close"])
    assert len(out) == 3
    assert all(isinstance(s, pd.Series) for s in out)


# --------------------------------------------------------------------------
# bollinger
# --------------------------------------------------------------------------


def test_bollinger_exact_with_sample_std(ramp):
    # window=5 over [1,2,3,4,5]: mean = 3
    # sample variance (ddof=1) = ((-2)^2+(-1)^2+0+1+4) / 4 = 10/4 = 2.5
    # sd = sqrt(2.5) = 1.58113883
    # upper = 3 + 2*1.58113883 = 6.16227766
    # lower = 3 - 2*1.58113883 = -0.16227766
    lower, mid, upper = t.bollinger(ramp, window=5, num_std=2.0)
    assert mid.iloc[-1] == pytest.approx(3.0)
    assert upper.iloc[-1] == pytest.approx(6.16227766, abs=1e-6)
    assert lower.iloc[-1] == pytest.approx(-0.16227766, abs=1e-6)


def test_bollinger_is_not_population_std(ramp):
    # population sd would be sqrt(2.0)=1.41421 -> upper = 5.82843.
    # ddof is the kind of default that silently produces plausible-but-wrong
    # numbers, which is exactly what this architecture is built to catch.
    _lower, _mid, upper = t.bollinger(ramp, window=5, num_std=2.0)
    assert upper.iloc[-1] != pytest.approx(5.82842712, abs=1e-4)


def test_bollinger_returns_lower_mid_upper_in_that_order(long_frame):
    lower, mid, upper = t.bollinger(long_frame["Close"])
    assert lower.iloc[-1] < mid.iloc[-1] < upper.iloc[-1]


# --------------------------------------------------------------------------
# atr
# --------------------------------------------------------------------------


def test_atr_of_constant_true_range_is_that_range():
    # Every bar has high-low = 2, and each bar's prior close equals its own low,
    # so the three TR candidates are 2, 2 and 0 -> TR == 2 on every bar.
    # (Bar 0 has no prior close: its only candidate is high-low = 2.)
    # Wilder-smoothing a constant 2 gives exactly 2.0 for any period.
    high = pd.Series([10.0, 11.0, 12.0, 13.0])
    low = pd.Series([8.0, 9.0, 10.0, 11.0])
    close = pd.Series([9.0, 10.0, 11.0, 12.0])
    assert t.atr(high, low, close, period=2).iloc[-1] == pytest.approx(2.0)


def test_atr_accounts_for_gaps_not_just_intraday_range():
    # A gap up: bar 1 is entirely above bar 0's close.
    #   bar0: h=10 l=9  c=10
    #   bar1: h=20 l=19 c=20  ->  h-l = 1, but |h - prev_close| = 10
    # An ATR that only looked at high-low would report 1 and miss the gap
    # completely. TR must be 10.
    high = pd.Series([10.0, 20.0])
    low = pd.Series([9.0, 19.0])
    close = pd.Series([10.0, 20.0])
    assert t.atr(high, low, close, period=1).iloc[-1] == pytest.approx(10.0)


def test_atr_is_never_negative(long_frame):
    out = t.atr(long_frame["High"], long_frame["Low"], long_frame["Close"]).dropna()
    assert (out >= 0).all()


# --------------------------------------------------------------------------
# week52_position
# --------------------------------------------------------------------------


def test_week52_position_midpoint():
    # low 100, high 200, latest 150 -> exactly halfway
    closes = [100.0, 200.0, 150.0]
    assert t.week52_position(pd.Series(closes)) == pytest.approx(50.0)


def test_week52_position_at_the_high_and_at_the_low():
    assert t.week52_position(pd.Series([100.0, 200.0])) == pytest.approx(100.0)
    assert t.week52_position(pd.Series([200.0, 100.0])) == pytest.approx(0.0)


def test_week52_position_flat_series_is_neutral_not_nan():
    # high == low -> 0/0. Must be 50.0; a NaN here reaches the report.
    got = t.week52_position(pd.Series([100.0] * 10))
    assert not math.isnan(got)
    assert got == pytest.approx(50.0)


def test_week52_position_uses_only_the_trailing_year():
    # 300 rows: a spike to 1000 sits at row 0, outside the trailing 252 window.
    # Include it and the position collapses toward 0; window correctly and the
    # latest close sits at the top of its actual 52-week range.
    closes = [1000.0] + [100.0] * 250 + [50.0] * 48 + [200.0]
    assert len(closes) == 300
    assert t.week52_position(pd.Series(closes)) == pytest.approx(100.0)


# --------------------------------------------------------------------------
# volume_trend
# --------------------------------------------------------------------------


def test_volume_trend_exact():
    # 60 rows: first 40 at 100, last 20 at 200
    #   mean(last 20) = 200
    #   mean(last 60) = (40*100 + 20*200) / 60 = 8000/60 = 133.3333
    #   ratio = 200 / 133.3333 = 1.5
    volume = pd.Series([100.0] * 40 + [200.0] * 20)
    assert t.volume_trend(volume, short=20, long=60) == pytest.approx(1.5)


def test_volume_trend_flat_volume_is_one():
    assert t.volume_trend(pd.Series([500.0] * 60), short=20, long=60) == pytest.approx(1.0)


def test_volume_trend_degrades_to_neutral_on_short_history():
    # fewer rows than `long` -> no baseline exists -> 1.0, not a fabricated ratio
    assert t.volume_trend(pd.Series([100.0] * 10), short=20, long=60) == pytest.approx(1.0)


def test_volume_trend_handles_zero_baseline():
    got = t.volume_trend(pd.Series([0.0] * 60), short=20, long=60)
    assert not math.isnan(got)
    assert got == pytest.approx(1.0)


# --------------------------------------------------------------------------
# all_technicals — the assembly, already written for you
# --------------------------------------------------------------------------


def test_all_technicals_wraps_every_value_with_computed_provenance(long_frame):
    out = t.all_technicals(long_frame)
    assert out, "expected at least one indicator"
    for key, datum in out.items():
        assert key in t.TECHNICAL_KEYS, f"unexpected key {key!r}"
        assert isinstance(datum, Datum)
        assert datum.prov.source == "computed"


def test_all_technicals_as_of_is_the_last_bar_not_today(long_frame):
    out = t.all_technicals(long_frame)
    expected = long_frame.index[-1].date()
    assert all(d.prov.as_of == expected for d in out.values())


def test_all_technicals_produces_every_key_given_enough_history(long_frame):
    # 300 bars is enough for sma_200, so nothing should be dropped
    assert set(t.all_technicals(long_frame)) == set(t.TECHNICAL_KEYS)


def test_all_technicals_drops_indicators_that_cannot_exist_yet():
    # 100 bars: a 200-day SMA genuinely does not exist. It must be ABSENT,
    # which becomes MISSING coverage — never 0.0, never NaN.
    short = make_frame([100.0 + i for i in range(100)])
    out = t.all_technicals(short)
    assert "sma_200" not in out
    assert "sma_50" in out
    assert all(not math.isnan(d.value) for d in out.values())
