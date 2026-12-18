"""Baseline evaluation of the V2 tin ore detector on its old validation split (Issue #33).

    uv run --group detect python -m agl_agent.baseline_eval

`audit` and `reference` are plain Python; only `runner` imports Ultralytics (optional `detect`
dependency group, AGPL-3.0, see Issue #33), at run time.
"""
