"""Evaluate the screen-state tree on labelled holdout frames (Issue #46; ADR 0001, criterion 3).

    uv run python -m agl_agent.state_eval [--dataset ID ...]

`labels` reads and checks a dataset's `labels.csv` next to its `index.csv`; `report` scores the
tree per state (plain Python, no pictures), so both are tested without the game's frames.
"""
