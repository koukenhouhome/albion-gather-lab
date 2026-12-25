"""Makes skipped real-frame tests visible in every pytest run (Issue #148).

The `*_real.py` tests need the local recordings, datasets and models in `AGL_DATA_ROOT`, and some
need an optional dependency group. Where those are missing (always in CI) they skip, and a skipped
test that would fail goes unnoticed. This prints how many were skipped and why at the end of the
run. `--require-real` turns such a skip into a failure; `npm run test:real` uses it.
"""

from collections import Counter
from typing import cast

import pytest

REAL_SUFFIX = "_real.py"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-real",
        action="store_true",
        help="fail when a real-frame test (*_real.py) is skipped",
    )


def _skipped_real(reporter: pytest.TerminalReporter) -> Counter[str]:
    """How many real-frame tests were skipped, per reason."""
    reasons: Counter[str] = Counter()
    for report in reporter.stats.get("skipped", []):
        if not report.nodeid.split("::")[0].endswith(REAL_SUFFIX):
            continue
        # A skip's longrepr is (path, line, "Skipped: <reason>").
        _, _, reason = cast("tuple[str, int, str]", report.longrepr)
        reasons[reason.removeprefix("Skipped: ")] += 1
    return reasons


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if (
        session.config.getoption("--require-real")
        and session.exitstatus == pytest.ExitCode.OK
        and isinstance(reporter, pytest.TerminalReporter)
        and _skipped_real(reporter)
    ):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    reasons = _skipped_real(terminalreporter)
    if not reasons:
        return
    # English: a console or CI log with another code page still shows it.
    terminalreporter.section("real-frame tests skipped")
    terminalreporter.line(f"{reasons.total()} real-frame tests (*{REAL_SUFFIX}) were skipped:")
    for reason, count in reasons.most_common():
        terminalreporter.line(f"  {count:4d}  {reason}")
    terminalreporter.line("Run them on the machine that has the recordings: npm run test:real")
