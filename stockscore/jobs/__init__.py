"""Scheduled jobs. The only always-on part of the system (doc 2 §02).

There is exactly one, and it only appends rows. Everything else in StockScore
runs on demand from the CLI — no queue, no daemon, no scheduler to babysit.
"""
