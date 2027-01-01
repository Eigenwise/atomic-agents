#!/usr/bin/env python3
"""Write the facts the plugin's skills share with the docs, from one source each.

A region in a Markdown file under docs/ or claude-plugin/ names that source:

    <!-- shared: docs/guides/hooks.md#Supported Hook Events (table) -->
    ...rewritten by this script, don't edit by hand...
    <!-- /shared -->

The source is a docs page and one of its headings: the whole section below it, or with
"(table)" or a fence language such as "(python)" the first block of that kind. It can also
be a name from CODE_SOURCES, for a fact whose real source is the code.

    uv run python scripts/sync_shared_facts.py          rewrites the regions
    uv run python scripts/sync_shared_facts.py --check  fails when one is out of date
"""

import argparse
import inspect
import json
from pathlib import Path
import posixpath
import re
import sys
import textwrap
import tomllib

from markdown_it import MarkdownIt

import atomic_agents
from atomic_agents import AgentConfig
import atomic_agents.context
from atomic_agents.utils import TokenCountResult

REPOSITORY = Path(__file__).resolve().parents[1]
FOLDERS_WITH_REGIONS = ("docs", "claude-plugin")
SITE_URL = "https://eigenwise.github.io/atomic-agents"
REPAIR = "uv run python scripts/sync_shared_facts.py"

REGION = re.compile(r"(?P<opening><!-- shared: (?P<source>[^\n]+?) -->\n).*?(?P<closing><!-- /shared -->)", re.DOTALL)
CODE_OR_LINK = re.compile(r"(?P<code>```.*?```|`[^`\n]*`)|\]\((?P<target>[^)\s]+)\)", re.DOTALL)
REGION_OPENING = re.compile(r"^<!-- shared: ", re.MULTILINE)
DOCS_SOURCE = re.compile(r"(?P<page>docs/[^#]+\.md)#(?P<heading>.+?)(?: \((?P<kind>\w+)\))?")


def agent_config_fields(_current: str) -> str:
    rows = ["| Field | Default | What it does |", "|---|---|---|"]
    for name, field in AgentConfig.model_fields.items():
        default = "required" if field.is_required() else f"`{literal(field.default)}`"
        rows.append(f"| `{name}` | {default} | {table_cell(field.description or '')} |")
    return "\n".join(rows)


def token_count_fields(_current: str) -> str:
    attributes = inspect.cleandoc(TokenCountResult.__doc__).split("Attributes:\n", 1)[1]
    described = dict(re.findall(r"^ {4}(\w+): (.+(?:\n {8}.+)*)", attributes, re.MULTILINE))
    if list(described) != list(TokenCountResult._fields):
        sys.exit("The docstring of TokenCountResult doesn't describe exactly its fields. Fix it in token_counter.py.")
    rows = [f"| `{name}` | {table_cell(description)} |" for name, description in described.items()]
    return "\n".join(["| Field | What it holds |", "|---|---|", *rows])


def framework_imports(_current: str) -> str:
    statements = []
    for module in (atomic_agents, atomic_agents.context):
        names = textwrap.fill(", ".join(module.__all__) + ",", width=90, initial_indent="    ", subsequent_indent="    ")
        statements.append(f"from {module.__name__} import (\n{names}\n)")
    return "\n".join(["```python", *statements, "```"])


def version_floors(current: str) -> str:
    """The region's own text, with every version requirement in it brought up to pyproject.toml."""
    with open(REPOSITORY / "pyproject.toml", "rb") as pyproject:
        project = tomllib.load(pyproject)["project"]

    requirements = dict(re.findall(r"^([\w-]+)(.*)$", "\n".join(project["dependencies"]), re.MULTILINE))
    requirements["atomic-agents"] = ">=" + ".".join(project["version"].split(".")[:2])
    for package in ("atomic-agents", "instructor", "pydantic"):
        current = re.sub(
            rf"\b{package}(\[[\w,-]+\])?>=[\d.]+(,<[\d.]+)?",
            lambda found: f"{package}{found[1] or ''}{requirements[package]}",
            current,
        )

    python = project["requires-python"]
    current = re.sub(r'requires-python = "[^"]+"', f'requires-python = "{python}"', current)
    return re.sub(r"\bPython 3\.\d+\+", f"Python {python.removeprefix('>=')}+", current)


CODE_SOURCES = {
    "AgentConfig fields": agent_config_fields,
    "TokenCountResult fields": token_count_fields,
    "framework imports": framework_imports,
    "version floors": version_floors,
}


def literal(value: object) -> str:
    return json.dumps(value) if isinstance(value, str) else repr(value)


def table_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def docs_excerpt(page: str, heading: str, kind: str | None) -> str:
    """The section under a heading, or its first table or fenced block of one language."""
    lines = (REPOSITORY / page).read_text(encoding="utf-8").splitlines()
    tokens = MarkdownIt().enable("table").parse("\n".join(lines))
    headings = [(token, tokens[at + 1].content) for at, token in enumerate(tokens) if token.type == "heading_open"]

    opening = next(token for token, title in headings if title == heading)
    start = opening.map[1]
    end = next((token.map[0] for token, _ in headings if token.map[0] >= start and token.tag <= opening.tag), len(lines))
    if kind is None:
        return "\n".join(lines[start:end])

    block = next(
        token
        for token in tokens
        if token.map
        and start <= token.map[0] < end
        and (token.type == "table_open" and kind == "table" or token.type == "fence" and token.info.strip() == kind)
    )
    return textwrap.dedent("\n".join(lines[block.map[0] : block.map[1]]))


def with_site_links(markdown: str, page: str) -> str:
    """Turn the links between docs pages into addresses that also work outside the docs."""
    folder = posixpath.dirname(page.removeprefix("docs/"))
    own_page = page.removeprefix("docs/").removesuffix(".md")

    def address(found: re.Match) -> str:
        if found["code"]:
            return found[0]
        target, _, anchor = found["target"].partition("#")
        if "://" in target:
            return found[0]
        if not target:
            name = own_page
        else:
            name = posixpath.normpath(target.lstrip("/") if target.startswith("/") else posixpath.join(folder, target))
        return f"]({SITE_URL}/{name.removesuffix('.md')}.html{'#' if anchor else ''}{anchor})"

    return CODE_OR_LINK.sub(address, markdown)


def content_for(source: str, current: str, document: Path) -> str:
    if source in CODE_SOURCES:
        return CODE_SOURCES[source](current)

    where = f"{document.relative_to(REPOSITORY).as_posix()}: the region '<!-- shared: {source} -->'"
    reference = DOCS_SOURCE.fullmatch(source)
    if not reference:
        known = ", ".join(CODE_SOURCES)
        sys.exit(f"{where} names neither a docs section (docs/page.md#Heading) nor one of: {known}.")
    try:
        excerpt = docs_excerpt(**reference.groupdict())
    except (FileNotFoundError, StopIteration):
        sys.exit(f"{where} finds nothing there. Point it at a heading and block that exist, or restore them in the docs.")
    return with_site_links(excerpt, reference["page"])


def rewritten(document: Path) -> str:
    """The document as it should read."""
    text = document.read_text(encoding="utf-8")
    regions = list(REGION.finditer(text))
    if len(regions) != len(REGION_OPENING.findall(text)):
        sys.exit(f"{document.relative_to(REPOSITORY).as_posix()} has a '<!-- shared: ... -->' without its '<!-- /shared -->'.")

    def filled(region: re.Match) -> str:
        current = region[0][len(region["opening"]) : -len(region["closing"])].strip("\n")
        content = content_for(region["source"], current, document).strip("\n")
        return f"{region['opening']}{content}\n{region['closing']}"

    return REGION.sub(filled, text)


def out_of_date() -> dict[Path, str]:
    """Each document whose regions differ from their sources, with what it should say."""
    documents = [document for folder in FOLDERS_WITH_REGIONS for document in sorted((REPOSITORY / folder).rglob("*.md"))]
    changes = {document: rewritten(document) for document in documents if "_build" not in document.parts}
    return {document: text for document, text in changes.items() if text != document.read_text(encoding="utf-8")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="change nothing, fail when a region is out of date")
    check = parser.parse_args().check

    changes = out_of_date()
    for document, text in changes.items():
        name = document.relative_to(REPOSITORY).as_posix()
        if check:
            print(f"{name} no longer says what its source says.")
        else:
            document.write_text(text, encoding="utf-8", newline="\n")
            print(f"Rewrote {name}")
    if check and changes:
        sys.exit(f"Repair with: {REPAIR}\nThen commit the files it rewrites.")


if __name__ == "__main__":
    main()
