"""CLI entry point.

    ./venv/bin/python -m stockscore.run RELIANCE.NS

One command, top to bottom, no services and no daemon (doc 2 §02). All this
module does is parse arguments and call `run_analysis` — keep it that way, so
the pipeline stays callable from a worker, a test, or a notebook without
dragging argparse along.
"""

import argparse
import sys

from stockscore import db
from stockscore.analyzer import run_analysis
from stockscore.instrument import equity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stockscore", description="Analyse one instrument.")
    parser.add_argument("symbol", help="e.g. RELIANCE.NS")
    parser.add_argument("--market", default="NSE")
    parser.add_argument(
        "--force", action="store_true", help="recompute even if today's run is cached"
    )
    parser.add_argument("--init-db", action="store_true", help="create tables, then exit")
    args = parser.parse_args(argv)

    if args.init_db:
        db.init_schema()
        print("schema ready")
        return 0

    db.init_schema()  # idempotent; keeps first-run friction at zero
    result = run_analysis(equity(args.symbol, market=args.market), force=args.force)

    cached = "  (cached — pass --force to recompute)" if result.from_cache else ""
    print(
        f"{result.instrument.symbol}  run {result.run_date}  "
        f"confidence {result.confidence:.0%}{cached}"
    )
    if result.report_path:
        print(f"report: {result.report_path}")
    for note in result.degraded:
        print(f"  degraded: {note}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
