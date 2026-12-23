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

from agl_agent.policy import Click, GatherMachine, Note, Rule, Sight
from agl_agent.state_eval.classify import classify_frame, load_frame
from agl_agent.watchdog import DEFAULT_TIMEOUT_S, Cause, Expiry, TransitionWatchdog
from agl_contracts import DecisionKind, StateSnapshot, Timestamp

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


def _snapshots(directory: Path) -> list[StateSnapshot]:
    """Every replayed frame through the state tree, at its recorded monotonic time."""
    with (directory / "frames.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))[FIRST - 1 : LAST]
    snapshots: list[StateSnapshot] = []
    for number, row in enumerate(rows, start=FIRST):
        frame = load_frame(directory / row["file"], int(row["frame_id"]))
        result = classify_frame(frame)
        snapshots.append(
            StateSnapshot(
                snapshot_id=f"{RUN}/{number}",
                run_id=RUN,
                ts=Timestamp(
                    monotonic_ns=int(row["monotonic_ns"]), session_ns=int(row["session_ns"])
                ),
                tree_version=1,
                frame=frame.meta.ref,
                path=result.path,
                elements=(),
            )
        )
    return snapshots


def _replay(snapshots: list[StateSnapshot], timeout_s: float) -> list[tuple[int, Expiry]]:
    """Feed every snapshot to a watchdog; return the recording frame numbers where it fired."""
    first = snapshots[0].ts
    started = Timestamp(monotonic_ns=first.monotonic_ns - first.session_ns, session_ns=0)
    watchdog = TransitionWatchdog(started, timeout_s)
    fired: list[tuple[int, Expiry]] = []
    for snapshot in snapshots:
        expiry = watchdog.observe(snapshot)
        if expiry is not None:
            fired.append((_number(snapshot), expiry))
    return fired


@pytest.fixture(scope="module")
def snapshots() -> list[StateSnapshot]:
    assert DIRECTORY is not None
    return _snapshots(DIRECTORY)


@pytest.fixture(scope="module")
def fired(snapshots: list[StateSnapshot]) -> list[tuple[int, Expiry]]:
    """At #66's first timeout of 15 s, which the stall outlasts: the mechanism on real frames."""
    return _replay(snapshots, 15.0)


def test_the_default_timeout_fires_on_neither(snapshots: list[StateSnapshot]) -> None:
    # 30 s (#89, decision 1): the stall ends on the login screen after 20.3 s, which the main
    # loop hands back on by itself (test_policy_real.py).
    assert _replay(snapshots, DEFAULT_TIMEOUT_S) == []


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


def test_the_agent_waits_through_both_and_hands_back_at_the_login_screen(
    snapshots: list[StateSnapshot],
) -> None:
    # Criterion 9 of #89: no input while the picture is unsettled, the reconnect waited out, and
    # the drop to the login screen handed back at once. No node observations: only the order of
    # the global rules is under test here.
    machine = GatherMachine(snapshots[0].ts)
    notes: list[tuple[int, Note]] = []
    for snapshot in snapshots:
        step = machine.step(Sight(snapshot, None, new_frame=True))
        notes += [(_number(snapshot), d) for d in step.decisions if isinstance(d, Note)]
        assert not any(isinstance(d, Click) for d in step.decisions)
        if step.finish:
            break
    waits = [n for n, note in notes if note.reason.startswith(Rule.WAIT_TRANSITION)]
    assert any(500 <= n <= 503 for n in waits)  # the reconnect dim
    assert any(565 <= n <= 570 for n in waits)  # the fade before the stall
    *_, (number, last) = notes
    assert last.kind is DecisionKind.HAND_BACK
    assert last.reason.startswith(Rule.DROPPED_TO_LOGIN)
    assert number > 657  # after the stall, not the timer
    assert [n.kind for _, n in notes].count(DecisionKind.HAND_BACK) == 1


def _number(snapshot: StateSnapshot | None) -> int:
    assert snapshot is not None
    return int(snapshot.snapshot_id.rsplit("/", 1)[1])
