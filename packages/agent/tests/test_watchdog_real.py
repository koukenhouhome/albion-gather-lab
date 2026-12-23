"""The transition watchdog replayed on recorded network trouble (Issue #66, criterion 5).

`recordings/i46/s6-06` (#46, #61) holds, among others, a "Reconnecting..." dim that recovered by
itself (frames 0501-0525, unknown for about 6.3 s) and a black screen after a zone change that
stalled for about 20 s before the client dropped to the login screen (frames 0577-0657, after
the zone passage's fade and loading screen from 0567). Frames 0460-0700, which hold both, go
through the state tree at their recorded monotonic times, as the main loop would see them; the
whole recording takes about 90 s. Skipped where the recording is not in `AGL_DATA_ROOT` (CI).
"""

import csv
import os
from pathlib import Path

import pytest

from agl_agent.state_eval.classify import classify_frame, load_frame
from agl_agent.watchdog import Cause, Expiry, TransitionWatchdog
from agl_contracts import StateSnapshot, Timestamp

RECORDING = Path("recordings") / "i46" / "s6-06"
RUN = "replay-s6-06"
FIRST, LAST = 460, 700
"""The frames replayed, numbered from 1 as in the recording's NOTES.md."""


def _directory() -> Path | None:
    root = os.environ.get("AGL_DATA_ROOT")
    directory = Path(root or ".") / RECORDING
    return directory if root and (directory / "frames.csv").is_file() else None


DIRECTORY = _directory()
pytestmark = pytest.mark.skipif(DIRECTORY is None, reason=f"{RECORDING} is not in AGL_DATA_ROOT")


def _replay(directory: Path) -> list[tuple[int, Expiry]]:
    """Feed every frame to a watchdog; return the recording frame numbers where it fired."""
    with (directory / "frames.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))[FIRST - 1 : LAST]
    started = int(rows[0]["monotonic_ns"]) - int(rows[0]["session_ns"])
    watchdog = TransitionWatchdog(Timestamp(monotonic_ns=started, session_ns=0))
    fired: list[tuple[int, Expiry]] = []
    for number, row in enumerate(rows, start=FIRST):
        frame = load_frame(directory / row["file"], int(row["frame_id"]))
        result = classify_frame(frame)
        snapshot = StateSnapshot(
            snapshot_id=f"{RUN}/{number}",
            run_id=RUN,
            ts=Timestamp(monotonic_ns=int(row["monotonic_ns"]), session_ns=int(row["session_ns"])),
            tree_version=1,
            frame=frame.meta.ref,
            path=result.path,
            elements=(),
        )
        expiry = watchdog.observe(snapshot)
        if expiry is not None:
            fired.append((number, expiry))
    return fired


@pytest.fixture(scope="module")
def fired() -> list[tuple[int, Expiry]]:
    assert DIRECTORY is not None
    return _replay(DIRECTORY)


def test_only_the_stalled_black_screen_fires(fired: list[tuple[int, Expiry]]) -> None:
    assert [(number, expiry.cause) for number, expiry in fired] == [(fired[0][0], Cause.UNKNOWN)]
    number, expiry = fired[0]
    # The transition starts with the fade at frame 0567 (fade, loading, then the stalled black);
    # at about 4 frames a second, 15 s later is about frame 0627.
    assert 565 <= _number(expiry.first) <= 570
    assert 620 <= number <= 635
    assert 15 <= expiry.elapsed_s < 15.5


def test_the_reconnect_that_recovered_does_not_fire(fired: list[tuple[int, Expiry]]) -> None:
    assert not any(500 <= number <= 570 for number, _ in fired)


def test_the_hand_back_decision_cites_the_stall(fired: list[tuple[int, Expiry]]) -> None:
    _, expiry = fired[0]
    record = expiry.hand_back("decision-replay")
    assert record.kind == "hand_back"
    assert record.reason.startswith("transition_watchdog: unknown for 15.")


def _number(snapshot: StateSnapshot | None) -> int:
    assert snapshot is not None
    return int(snapshot.snapshot_id.rsplit("/", 1)[1])
