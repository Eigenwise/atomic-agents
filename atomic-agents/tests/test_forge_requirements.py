import tomllib

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from document_examples import REPOSITORY

TOOLS = sorted(path.parent for path in (REPOSITORY / "atomic-forge" / "tools").glob("*/requirements.txt"))
VERSION = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def requirements_of(tool):
    lines = (tool / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [Requirement(line) for line in lines if line.strip() and not line.lstrip().startswith("#")]


def test_there_are_tools_to_check():
    assert len(TOOLS) > 10


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_a_tools_requirements_name_the_packages_of_its_pyproject(tool):
    declared = tomllib.loads((tool / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert sorted(canonicalize_name(r.name) for r in requirements_of(tool)) == sorted(
        canonicalize_name(Requirement(line).name) for line in declared
    )


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_a_tools_requirements_accept_this_atomic_agents(tool):
    (atomic_agents,) = [r for r in requirements_of(tool) if canonicalize_name(r.name) == "atomic-agents"]
    assert atomic_agents.specifier.contains(VERSION)
