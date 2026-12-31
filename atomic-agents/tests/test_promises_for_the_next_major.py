"""Keep the next major version from going out while the package still says "this becomes an error in 3.0".

Every warning names the version it ends in, so a search for that version finds all that has to change.
Once it is out, put the one after it here.
"""

import ast
from pathlib import Path
import re
import tomllib

import pytest

from document_examples import REPOSITORY

NEXT_MAJOR = 3
NAMES_THE_NEXT_MAJOR = re.compile(rf"(?<![\d.]){NEXT_MAJOR}\.0(?!\d)")
PACKAGE = REPOSITORY / "atomic-agents" / "atomic_agents"
WARNS_ABOUT_A_CHANGE = re.compile(r"\bwarn_caller\(|(?:Future|Deprecation)Warning\b")
PASSES_WARNINGS_ON = PACKAGE / "base" / "_caller_warning.py"


def overdue_promises(package: Path, version: str) -> list[str]:
    """Every line that still promises something for the next major version, once `version` is that far."""
    if int(version.partition(".")[0]) < NEXT_MAJOR:
        return []
    return [
        f"{path.relative_to(package).as_posix()}:{number}: {line.strip()}"
        for path in sorted(package.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if NAMES_THE_NEXT_MAJOR.search(line)
    ]


def warnings_without_a_version(source: str) -> list[str]:
    """Every call that warns about a coming change without naming the version it comes in."""
    calls = [ast.unparse(node) for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    return [call for call in calls if WARNS_ABOUT_A_CHANGE.search(call) and not NAMES_THE_NEXT_MAJOR.search(call)]


def test_every_promise_for_the_next_major_is_kept_before_it_goes_out() -> None:
    version = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

    overdue = overdue_promises(PACKAGE, version)

    assert not overdue, f"This is version {version}, and these lines still promise a change:\n" + "\n".join(overdue)


def test_every_warning_about_a_change_names_its_version() -> None:
    unnamed = {
        path.relative_to(PACKAGE).as_posix(): calls
        for path in sorted(PACKAGE.rglob("*.py"))
        if path != PASSES_WARNINGS_ON and (calls := warnings_without_a_version(path.read_text(encoding="utf-8")))
    }

    assert not unnamed


@pytest.mark.parametrize(
    "version, is_overdue", [("2.17.0", False), ("2.30.1", False), ("3.0.0rc1", True), ("3.0.0", True), ("10.2.0", True)]
)
def test_a_promise_is_overdue_from_the_first_candidate_on(tmp_path: Path, version: str, is_overdue: bool) -> None:
    (tmp_path / "config.py").write_text('MINIMUM = "13.0"\nwarn_caller("An error in 3.0.")\n', encoding="utf-8")

    overdue = overdue_promises(tmp_path, version)

    assert overdue == (['config.py:2: warn_caller("An error in 3.0.")'] if is_overdue else [])


@pytest.mark.parametrize("call", ['warn_caller("Soon an error.")', 'warnings.warn("Going away.", DeprecationWarning)'])
def test_a_warning_without_a_version_is_found(call: str) -> None:
    assert warnings_without_a_version(call) == [ast.unparse(ast.parse(call))]
