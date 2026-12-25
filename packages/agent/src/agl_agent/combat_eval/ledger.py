"""The record that a holdout set was evaluated, and with which code (Issue #142, criterion 2).

One JSON line when an evaluation starts, before a single frame is judged, and one when it ends, in
`<data root>/trials/combat_eval/<dataset>.jsonl`. The file is only ever appended to. A run that
broke off leaves its first line, so it shows as well.
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path


class LedgerError(RuntimeError):
    """The evaluation cannot be recorded, so it must not run."""


def ledger_path(data_root: Path, dataset: str) -> Path:
    return data_root / "trials" / "combat_eval" / f"{dataset}.jsonl"


def entries(path: Path) -> list[dict[str, object]]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise LedgerError(f"cannot read {path}: {exc}") from exc
    try:
        return [json.loads(line) for line in text.splitlines()]
    except ValueError as exc:
        raise LedgerError(f"{path} is damaged: {exc}") from exc


def append(path: Path, entry: dict[str, object]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise LedgerError(f"cannot write {path}: {exc}") from exc


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def committed_code(repository: Path) -> str:
    """The commit the working tree is at; `LedgerError` when it holds anything not committed, since
    the number would then not say which code and labels were used."""

    def git(*args: str) -> str:
        try:
            done = subprocess.run(
                ["git", *args],
                cwd=repository,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise LedgerError(f"cannot ask git for the commit: {exc}") from exc
        return done.stdout.strip()

    if git("status", "--porcelain"):
        raise LedgerError("commit everything first: the record names the commit that was evaluated")
    return git("rev-parse", "HEAD")
