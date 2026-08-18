"""Quarterly results — PDF in, typed quarters out (build-plan Step 4).

The one genuinely fiddly bit of this whole build is *getting* Indian results
PDFs; doc 2 §05 says so outright and tells you not to let it block v1. So this
module reads whatever is in `Settings.filings_dir` and does not care how it got
there — drop four PDFs in by hand today, automate the BSE fetch later behind the
same function signature.

Two halves, split on purpose:

* `extract_text` — pdfplumber, no LLM, unit-testable, and the place every
  provider quirk (empty page, image-only scan) is handled.
* `read_quarters` — the cheap model turning that text into `QuarterFacts`.

The prompt does one job and says so: transcribe, don't infer. A revenue figure
the model cannot find must come back None, for exactly the reason
`compute/ratios.py` refuses to turn absence into 0.0 — and because
`guardrails.verify_numbers` later checks the prose against these numbers, a
hallucinated figure here would launder itself into looking verified.
"""

from pathlib import Path

from pydantic import BaseModel, Field

from stockscore.evidence import QuarterFacts
from stockscore.reason.base import Reasoner, Tier

#: How much of each PDF to send. Results releases put the numbers in the first
#: few pages and the boilerplate at the back, and a cheap model over 60 pages of
#: notes-to-accounts is money spent to make extraction harder.
MAX_PAGES = 8
MAX_CHARS = 40_000

SYSTEM = """\
You transcribe figures from Indian listed-company quarterly results documents.

Rules, in order of importance:
1. Copy figures that appear in the document. Never estimate, never annualise,
   never convert between units, never carry a number over from your own
   knowledge of the company.
2. If a figure is not present in the text you were given, return null for it.
   Null is the correct, expected answer for a missing figure. A plausible guess
   is a defect, not a courtesy.
3. `revenue` is total income from operations for the quarter, in the units the
   document itself uses (usually INR crore) — do not rescale it.
4. `margin_pct` is net profit as a percentage of revenue, as a number like 8.4.
   Only fill it if both figures are stated; do not compute it from figures you
   inferred.
5. `guidance` is a short verbatim-ish paraphrase of forward-looking commentary,
   or null if the document contains none.
6. `period` is the fiscal quarter the document reports, e.g. "Q1 FY27".
"""


class QuarterSet(BaseModel):
    """The extraction contract (doc 2 C7).

    A list wrapper rather than a bare list because structured outputs need a
    JSON object at the top level — and because it gives the model an obvious
    place to put nothing at all.
    """

    quarters: list[QuarterFacts] = Field(default_factory=list)


def extract_text(path: Path, *, max_pages: int = MAX_PAGES, max_chars: int = MAX_CHARS) -> str:
    """First `max_pages` of a PDF as plain text. Empty string if unreadable.

    Never raises: a corrupt or image-only PDF degrades the results dimension,
    it does not take the run down. An image-only scan yields "" here, which is
    honest — we genuinely got no text out of it.
    """
    try:
        import pdfplumber
    except ImportError:
        return ""

    chunks: list[str] = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:max_pages]:
                chunks.append(page.extract_text() or "")
    except Exception:
        return ""
    return "\n".join(chunks)[:max_chars].strip()


def find_filings(directory: Path, symbol: str) -> list[Path]:
    """PDFs for one symbol, newest filename last.

    Convention over configuration: any PDF whose name contains the symbol stem
    (`RELIANCE` for `RELIANCE.NS`) counts, so dropping
    `RELIANCE_Q1FY27.pdf` in the folder is the entire integration.
    """
    if not directory.is_dir():
        return []
    stem = symbol.partition(".")[0].upper()
    return sorted(p for p in directory.glob("*.pdf") if stem in p.name.upper())


def read_quarters(
    reasoner: Reasoner, directory: Path, symbol: str, *, limit: int = 4
) -> list[QuarterFacts]:
    """Read up to `limit` most recent filings into typed quarters.

    One model call per document rather than one over all four: a single
    transcription task per prompt is both cheaper to get right and easier to
    attribute when a figure looks wrong.
    """
    quarters: list[QuarterFacts] = []
    for path in find_filings(directory, symbol)[-limit:]:
        text = extract_text(path)
        if not text:
            reasoner.errors.append(f"results: no extractable text in {path.name}")
            continue
        result = reasoner.structured(
            system=SYSTEM,
            prompt=(
                f"Document filename: {path.name}\n"
                f"Company symbol: {symbol}\n\n"
                "Transcribe every fiscal quarter this document reports figures for.\n"
                "Return null for any figure that is not stated in the text below.\n\n"
                "--- BEGIN DOCUMENT TEXT ---\n"
                f"{text}\n"
                "--- END DOCUMENT TEXT ---"
            ),
            schema=QuarterSet,
            tier=Tier.CHEAP,
        )
        if result is not None:
            quarters.extend(result.quarters)
    return quarters
