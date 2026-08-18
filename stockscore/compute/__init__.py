"""The deterministic plane — doc 2 C5.

Pure functions. Data in, numbers out. No I/O, no model, no hidden state.

That constraint is not stylistic: it is what makes these numbers
*un-hallucinable* and trivially unit-testable. RSI is a formula, not a question
for an LLM. Nothing in this package may import `reason/`, open a socket, or
touch the database.
"""
