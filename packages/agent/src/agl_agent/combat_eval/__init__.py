"""Evaluate the fast look at the health bars on labelled recordings (Issue #142).

    uv run python -m agl_agent.combat_eval --help

`labels` reads and checks a dataset (docs/datasets/combat_holdout.md) and picks the frames that
count; `sheets` draws the pictures to label from; `replay` runs `CombatWatcher` over the clips;
`score` compares the two; `ledger` keeps the record that a holdout set was evaluated once.
Making the labels never runs the code they judge: only `rehearse` and `run` do.
"""
