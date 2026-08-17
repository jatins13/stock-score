# StockScore

Multi-agent stock analysis for NSE/BSE equities, built so it can't quietly lie:
code owns the numbers, a language model only ever arranges numbers code already
produced.

**Status: week 1 — the deterministic data plane.** No LLM yet, on purpose.

- Design docs: [`docs/StockScore_Design/0_Index.html`](docs/StockScore_Design/0_Index.html)
- **Start here: [`WEEK1.md`](WEEK1.md)** — what's built, what you build, and what to read.

```bash
docker compose up -d
./venv/bin/python -m stockscore.run RELIANCE.NS
```

Informational only — not investment advice.
