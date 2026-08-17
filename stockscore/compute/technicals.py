"""Technical indicators — YOUR CODE GOES HERE.

Everything below `# --- primitives ---` is a stub. `tests/test_technicals.py`
specifies each one with exact, hand-derivable expected values; implement until
`./venv/bin/pytest tests/test_technicals.py` is green.

Why you and not the machine: this is build-plan Step 2 and learning-plan
Stage 0 at the same time. The bar is "you write typed, tested Python without
mentally translating from Java" (doc 6 §04), and pandas Series arithmetic is
precisely the idiom that does not transfer from a JVM background. Each of these
is 1-4 lines in idiomatic pandas. If you find yourself writing a `for` loop
over an index, stop — that is the Java instinct, and the vectorised form is
both shorter and what the tests were written against.

Pandas facts verified on this project's pinned versions (pandas 3.0.5):
  * `s.rolling(n).mean()`      -> simple moving average, first n-1 are NaN
  * `s.rolling(n).std()`       -> SAMPLE std, ddof=1 by default
  * `s.ewm(span=n, adjust=False).mean()` -> the recursive EMA, alpha = 2/(n+1)
  * `s.ewm(alpha=1/n, adjust=False).mean()` -> WILDER smoothing (used by RSI/ATR)
  * `s.diff()`, `s.shift(1)`, `s.clip(lower=0)` — all vectorised, no loops
"""

import pandas as pd

from stockscore.evidence import Datum, Provenance

# --------------------------------------------------------------------------
# --- primitives --- implement these
# --------------------------------------------------------------------------


def sma(close: pd.Series, window: int) -> pd.Series:
    """Simple moving average over `window` periods.

    The first `window - 1` entries must be NaN, not backfilled — a 20-day
    average does not exist on day 3, and inventing one is exactly the kind of
    quiet lie this whole architecture exists to prevent.
    """
    return close.rolling(window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    """Exponential moving average, alpha = 2 / (span + 1), recursive form.

    Use `adjust=False`. With `adjust=True` (the pandas default) early values are
    rescaled and you get a different, non-standard series that will not match
    any charting package.
    """
    return close.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index, 0..100.

    delta      = close.diff()
    gain       = delta.clip(lower=0)
    loss       = (-delta).clip(lower=0)
    avg_gain   = Wilder smoothing of gain  over `period`
    avg_loss   = Wilder smoothing of loss  over `period`
    rs         = avg_gain / avg_loss
    rsi        = 100 - 100 / (1 + rs)

    "Wilder smoothing" over n = `.ewm(alpha=1/n, adjust=False).mean()`.
    It is NOT `ewm(span=n)` (that is alpha = 2/(n+1)) and NOT a simple rolling
    mean. The tests pin this: a 14-up-then-2-down series gives 86.2245 under
    Wilder and 85.714 under a rolling mean, so a wrong smoother fails loudly.

    Edge case the tests check: an unbroken uptrend makes avg_loss 0, so `rs` is
    inf and RSI must come out as exactly 100.0, not NaN. Dividing by zero in
    pandas yields inf rather than raising, which makes the formula above give
    100 for free — verify that rather than special-casing it.
    """
    delta = close.diff()
    avg_gain = _wilder(delta.clip(lower=0), period)
    avg_loss = _wilder((-delta).clip(lower=0), period)
    # avg_loss == 0 -> rs == inf -> 100 - 100/inf == 100.0, no special case
    return 100 - 100 / (1 + avg_gain / avg_loss)


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (macd_line, signal_line, histogram).

    macd_line   = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    histogram   = macd_line - signal_line

    Note it is an EMA *of an EMA difference* — build it out of your own `ema`
    rather than reaching for `ewm` a second time. Reuse is the point: if `ema`
    is right, this is three lines and cannot drift from it.
    """
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def bollinger(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (lower, mid, upper).

    mid   = sma(close, window)
    sd    = close.rolling(window).std()      # ddof=1, the pandas default
    upper = mid + num_std * sd
    lower = mid - num_std * sd

    ddof matters: on [1,2,3,4,5] the sample std is sqrt(2.5) = 1.5811 but the
    population std is sqrt(2.0) = 1.4142. The test uses the sample value.
    """
    mid = sma(close, window)
    sd = close.rolling(window).std()  # ddof=1, the pandas default
    return mid - num_std * sd, mid, mid + num_std * sd


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range — Wilder-smoothed true range.

    prev_close = close.shift(1)
    tr = max of (high - low,
                 abs(high - prev_close),
                 abs(low  - prev_close))     # element-wise across 3 Series
    atr = Wilder smoothing of tr over `period`

    Doing the element-wise max of three Series is the pandas idiom worth
    learning here: `pd.concat([a, b, c], axis=1).max(axis=1)`. Reaching for
    `zip()` and `max()` row by row works and is roughly 100x slower.
    """
    prev_close = close.shift(1)
    # element-wise max of three Series; .max(axis=1) skips the NaN candidates
    # on bar 0, where there is no prior close
    candidates = [high - low, (high - prev_close).abs(), (low - prev_close).abs()]
    tr = pd.concat(candidates, axis=1).max(axis=1)
    return _wilder(tr, period)


def week52_position(close: pd.Series) -> float:
    """Where the latest close sits in its trailing 52-week range, 0..100.

    Use the last 252 rows (roughly one trading year) — or all of them if the
    series is shorter, which is the newly-listed-stock case.

        (latest - low) / (high - low) * 100

    Return 50.0 when high == low: a flat series is neither at its high nor its
    low, and 0/0 must not become NaN in a report.
    """
    window = close.iloc[-252:]
    low, high = float(window.min()), float(window.max())
    if high == low:
        return 50.0
    return float((window.iloc[-1] - low) / (high - low) * 100)


def volume_trend(volume: pd.Series, short: int = 20, long: int = 60) -> float:
    """Ratio of recent to baseline average volume: mean(last `short`) /
    mean(last `long`).

    > 1 means participation is picking up, which is what confirms a price move.
    Return 1.0 (neutral, "no information") when the baseline is 0 or when there
    are fewer than `long` rows — not NaN, and not a fabricated signal.
    """
    if len(volume) < long:
        return 1.0
    baseline = float(volume.iloc[-long:].mean())
    if baseline == 0:
        return 1.0
    return float(volume.iloc[-short:].mean()) / baseline


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder smoothing: alpha = 1/n, recursive. NOT ewm(span=n) (alpha =
    2/(n+1)) and not a rolling mean — RSI and ATR are both defined on this one."""
    return series.ewm(alpha=1 / period, adjust=False).mean()


# --------------------------------------------------------------------------
# --- assembly --- already written; it goes green when the primitives do
# --------------------------------------------------------------------------

#: Keys promoted into the evidence store. Named exactly as the report and (in
#: Step 5) the technicals sub-score will look them up.
TECHNICAL_KEYS: tuple[str, ...] = (
    "sma_50",
    "sma_200",
    "ema_20",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_upper",
    "bb_lower",
    "atr_14",
    "week52_position",
    "volume_trend",
)


def all_technicals(bars: pd.DataFrame, as_of: pd.Timestamp | None = None) -> dict[str, Datum]:
    """Compute every indicator and wrap each in a provenanced `Datum`.

    `prov.source = "computed"`: these numbers are derived, so their provenance
    is this module, and `as_of` is the date of the last bar they were computed
    over — never today. A Friday-close indicator read on Monday is a Friday
    number and must say so.

    NaN is dropped rather than coerced. A 200-day SMA on 100 bars genuinely does
    not exist, and its absence becomes MISSING coverage downstream instead of a
    zero that pollutes the arithmetic.
    """
    close, high, low, volume = bars["Close"], bars["High"], bars["Low"], bars["Volume"]
    last_ts = as_of if as_of is not None else bars.index[-1]
    prov = Provenance.computed(as_of=pd.Timestamp(last_ts).date())

    macd_line, macd_sig, macd_hist = macd(close)
    bb_lower, _bb_mid, bb_upper = bollinger(close)

    raw: dict[str, float | None] = {
        "sma_50": _last(sma(close, 50)),
        "sma_200": _last(sma(close, 200)),
        "ema_20": _last(ema(close, 20)),
        "rsi_14": _last(rsi(close)),
        "macd": _last(macd_line),
        "macd_signal": _last(macd_sig),
        "macd_hist": _last(macd_hist),
        "bb_upper": _last(bb_upper),
        "bb_lower": _last(bb_lower),
        "atr_14": _last(atr(high, low, close)),
        "week52_position": week52_position(close),
        "volume_trend": volume_trend(volume),
    }
    return {k: Datum.of(v, prov) for k, v in raw.items() if v is not None}


def _last(series: pd.Series) -> float | None:
    """Last non-NaN value of a series, or None if there isn't one."""
    if series is None or len(series) == 0:
        return None
    tail = series.dropna()
    return float(tail.iloc[-1]) if len(tail) else None
