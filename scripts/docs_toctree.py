"""The pages of the documentation, as its toctrees order them."""

from pathlib import Path
import re
import sys
from typing import NamedTuple

from markdown_it import MarkdownIt

FIRST_SENTENCE = re.compile(r".+?[.!?](?=\s|$)")


class Page(NamedTuple):
    name: str
    """The path from the docs folder without its suffix, as a toctree writes it."""
    title: str
    summary: str | None
    children: list["Page"]

    def with_descendants(self) -> list["Page"]:
        return [self] + [page for child in self.children for page in child.with_descendants()]


def read_docs(docs: Path) -> Page:
    """The home page with every other page under it. Stops on a page no toctree holds."""
    home = read_page(docs, "index")
    listed = {page.name for page in home.with_descendants()}
    for source in sorted(docs.rglob("*.md")):
        name = source.relative_to(docs).with_suffix("").as_posix()
        if name not in listed and not name.startswith("_"):
            parent = (source.parent.relative_to(docs) / "index.md").as_posix()
            sys.exit(
                f"docs/{name}.md is in no toctree, so llms.txt and llms-docs.txt would leave it out. "
                f"Add it to the toctree of the page above it, for example docs/{parent}."
            )
    return home


def read_page(docs: Path, name: str) -> Page:
    tokens = MarkdownIt().parse((docs / f"{name}.md").read_text(encoding="utf-8"))
    title_at = next((at for at, token in enumerate(tokens) if token.type == "heading_open" and token.tag == "h1"), None)
    if title_at is None:
        sys.exit(f"docs/{name}.md has no '# ' title, so there is nothing to call it in llms.txt. Give it one.")

    children = []
    for entry in toctree_entries(tokens):
        child = entry.removeprefix("/") if entry.startswith("/") else (Path(name).parent / entry).as_posix()
        child = child.removesuffix(".md")
        if not (docs / f"{child}.md").is_file():
            sys.exit(f"docs/{name}.md lists {entry} in a toctree, but docs/{child}.md doesn't exist.")
        children.append(read_page(docs, child))

    return Page(name, plain_text(tokens[title_at + 1]), summary_after(tokens[title_at + 3 :]), children)


def toctree_entries(tokens) -> list[str]:
    entries = []
    for token in tokens:
        if token.type == "fence" and token.info.startswith("{toctree}"):
            lines = [line.strip() for line in token.content.splitlines()]
            # An entry is a page, or "Another title <page>". Lines starting with ":" are options.
            entries += [re.sub(r"^.*<(.+)>$", r"\1", line) for line in lines if line and not line.startswith(":")]
    return entries


def summary_after(tokens) -> str | None:
    """The first sentence of running text before the next heading."""
    for at, token in enumerate(tokens):
        if token.type == "heading_open":
            break
        if token.type == "paragraph_open" and token.level == 0:
            if sentence := FIRST_SENTENCE.match(plain_text(tokens[at + 1])):
                return sentence[0]
    return None


def plain_text(inline) -> str:
    parts = {"text": "{}", "code_inline": "`{}`", "softbreak": " "}
    return "".join(parts[child.type].format(child.content) for child in inline.children if child.type in parts)
