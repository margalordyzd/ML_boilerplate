# Notebooks

Place exploratory notebooks here. Install the optional tools with
`uv sync --locked --dev --group notebooks`, then run `uv run jupyter lab`.
Do not expose the server publicly.

Move reusable logic into `src/ml_project/` and test it there. Clear cell outputs
before committing, avoid embedding datasets or secrets, and record input versions,
parameters, and seeds so experiments can be reproduced.
