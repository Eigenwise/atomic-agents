"""Lists in the docs that have to name everything the repository holds."""

import re

from document_examples import REPOSITORY
from instructor.core.hooks import HookName

from atomic_agents.agents.atomic_agent import _LOCAL_HOOK_EVENTS

DOCS = REPOSITORY / "docs"


def section(page, heading: str) -> str:
    text = (DOCS / page).read_text(encoding="utf-8")
    return re.split(r"\n##+ ", text.split(f"{heading}\n", 1)[1])[0]


def folders(parent: str) -> set[str]:
    return {folder.name for folder in (REPOSITORY / parent).iterdir() if folder.is_dir() and not folder.name.startswith(".")}


def test_the_examples_page_links_every_example():
    page = (DOCS / "examples" / "index.md").read_text(encoding="utf-8")
    linked = set(re.findall(r"/tree/main/atomic-examples/([\w-]+)", page))

    assert linked == folders("atomic-examples"), "Edit docs/examples/index.md"


def test_the_tools_guide_lists_every_forge_tool():
    listed = re.findall(r"^- \*\*(.+?)\*\*", section("guides/tools.md", "### Available tools"), re.MULTILINE)

    assert len(listed) == len(folders("atomic-forge/tools")), "Edit 'Available tools' in docs/guides/tools.md"


def test_the_hooks_guide_names_every_event():
    named = set(re.findall(r"^\| `([\w:]+)`", section("guides/hooks.md", "## Supported Hook Events"), re.MULTILINE))

    assert named == {hook.value for hook in HookName} | _LOCAL_HOOK_EVENTS, "Edit the event table in docs/guides/hooks.md"
