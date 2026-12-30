#!/usr/bin/env python3
"""
Generate separate and combined llms.txt files:
- llms-docs.txt: Documentation only
- llms-source.txt: Source code only
- llms-examples.txt: Examples only
- llms-full.txt: Everything combined
"""

import os
import re
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import List, Tuple

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify as md

import atomic_agents
import atomic_agents.context
from docs_toctree import Page, read_docs

# Define paths
PROJECT_ROOT = Path(__file__).parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
# The package people install. Its tests are most of the folder above it and teach an assistant little about using it.
FRAMEWORK_DIR = PROJECT_ROOT / "atomic-agents" / "atomic_agents"
ATOMIC_EXAMPLES_DIR = PROJECT_ROOT / "atomic-examples"
SINGLEHTML_DIR = DOCS_DIR / "_build" / "singlehtml"

# Output files
OUTPUT_INDEX = DOCS_DIR / "llms.txt"
OUTPUT_DOCS = DOCS_DIR / "llms-docs.txt"
OUTPUT_SOURCE = DOCS_DIR / "llms-source.txt"
OUTPUT_EXAMPLES = DOCS_DIR / "llms-examples.txt"
OUTPUT_FULL = DOCS_DIR / "llms-full.txt"

SITE_URL = "https://eigenwise.github.io/atomic-agents"
REPOSITORY_URL = "https://github.com/eigenwise/atomic-agents"
GENERATED_FOR = "Generated for use with Large Language Models and AI assistants."

# File extensions to include in source code
SOURCE_CODE_EXTENSIONS = {".py", ".md", ".txt", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".json"}

# Directories to exclude
EXCLUDE_DIRS = {
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "env",
    ".env",
    "node_modules",
    "build",
    "dist",
    ".egg-info",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}


def create_section_divider(title: str, level: int = 1) -> str:
    """Create a clear section divider."""
    border = "=" * 80 if level == 1 else "-" * 80
    return f"\n\n{border}\n{title}\n{border}\n\n"


def get_files_to_include(directory: Path, extensions: set) -> List[Tuple[Path, str]]:
    """
    Get all files to include from a directory, respecting exclusions.
    Returns list of (file_path, relative_path_string) tuples.
    """
    files_to_include = []

    for root, dirs, files in os.walk(directory):
        # Remove excluded directories from dirs to prevent walking into them
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]

        root_path = Path(root)
        for file in files:
            file_path = root_path / file
            if file_path.suffix.lower() in extensions:
                relative_path = file_path.relative_to(directory)
                files_to_include.append((file_path, relative_path.as_posix()))

    if not files_to_include:
        sys.exit(
            f"Nothing to read in {directory}. Did it move? Update the paths at the top of scripts/generate_llms_files.py."
        )
    return sorted(files_to_include, key=lambda x: x[1])


def extract_documentation_from_html() -> str:
    """Extract documentation from built HTML."""
    html_file = SINGLEHTML_DIR / "index.html"
    if not html_file.exists():
        sys.exit(f"{html_file} is missing. Build it first: cd docs && uv run make singlehtml")

    soup = BeautifulSoup(html_file.read_text(encoding="utf-8"), "html.parser")
    doc_main = soup.find("div", {"role": "main"})
    if doc_main is None:
        sys.exit(f'{html_file} has no element with role="main", so there is no telling where the documentation is.')
    return md(str(without_web_navigation(doc_main)), code_language_callback=code_language)


def without_web_navigation(doc_main: Tag) -> Tag:
    """Drop what only works on the website: the anchor beside each heading, and links to other places in it."""
    for anchor in doc_main.select("a.headerlink"):
        anchor.decompose()
    for link in doc_main.select("a[href]"):
        if "://" not in link["href"]:
            link.unwrap()
    return doc_main


def code_language(pre: Tag) -> str:
    """The language Sphinx put on the block around a `<pre>`, or nothing."""
    block = pre.find_parent("div", class_=re.compile("^highlight-"))
    language = next((name for name in block["class"] if name.startswith("highlight-")), "") if block else ""
    return language.removeprefix("highlight-").replace("default", "")


def process_source_file(file_path: Path, relative_path: str) -> str:
    """Process a single source file for inclusion."""
    output = f"\n### File: {relative_path}\n\n"

    content = file_path.read_text(encoding="utf-8")

    # Add code fence for syntax highlighting
    if file_path.suffix == ".py":
        output += "```python\n"
    elif file_path.suffix in [".yml", ".yaml"]:
        output += "```yaml\n"
    elif file_path.suffix == ".json":
        output += "```json\n"
    elif file_path.suffix == ".toml":
        output += "```toml\n"
    elif file_path.suffix == ".md":
        output += ""  # Markdown doesn't need code fence
    else:
        output += "```\n"

    output += content

    if file_path.suffix != ".md":
        output += "\n```\n"

    return output


def document_header(title: str, description: str, second_line: str = GENERATED_FOR) -> str:
    """The title block every bundle starts with."""
    content = create_section_divider(title, 1)
    content += f"{description}\n"
    content += f"{second_line}\n"
    content += "Project Repository: https://github.com/eigenwise/atomic-agents\n"
    return content


def framework_source() -> str:
    """Every source file of the framework."""
    files = get_files_to_include(FRAMEWORK_DIR, SOURCE_CODE_EXTENSIONS)
    return "".join(
        process_source_file(file_path, f"atomic-agents/atomic_agents/{relative_path}") for file_path, relative_path in files
    )


def example_section(example_dir: Path) -> str:
    """One example: its README, then its source files."""
    content = create_section_divider(f"Example: {example_dir.name}", 2)

    github_url = f"https://github.com/eigenwise/atomic-agents/tree/main/atomic-examples/{example_dir.name}"
    content += f"**View on GitHub:** {github_url}\n\n"

    readme = next(example_dir.glob("README.*"), None)
    if readme:
        content += "## Documentation\n\n"
        content += readme.read_text(encoding="utf-8") + "\n\n"

    content += "## Source Code\n\n"
    for file_path, relative_path in get_files_to_include(example_dir, SOURCE_CODE_EXTENSIONS):
        # The example's own README is already there as documentation.
        if file_path != readme:
            content += process_source_file(file_path, f"atomic-examples/{example_dir.name}/{relative_path}")
    return content


def all_examples() -> str:
    example_dirs = sorted(d for d in ATOMIC_EXAMPLES_DIR.iterdir() if d.is_dir() and d.name not in EXCLUDE_DIRS)
    if not example_dirs:
        sys.exit(f"Nothing to read in {ATOMIC_EXAMPLES_DIR}. Did the examples move?")
    return "".join(example_section(example_dir) for example_dir in example_dirs)


def generate_documentation_only() -> str:
    """Generate documentation-only content."""
    content = document_header(
        "ATOMIC AGENTS DOCUMENTATION", "This file contains the complete documentation for the Atomic Agents framework."
    )
    content += create_section_divider("DOCUMENTATION", 1)
    content += extract_documentation_from_html()
    content += create_section_divider("END OF DOCUMENT", 1)
    return content


def generate_source_code_only() -> str:
    """Generate source code-only content."""
    content = document_header(
        "ATOMIC AGENTS SOURCE CODE", "This file contains the complete source code for the Atomic Agents framework."
    )
    content += framework_source()
    content += create_section_divider("END OF DOCUMENT", 1)
    return content


def generate_examples_only() -> str:
    """Generate examples-only content."""
    content = document_header(
        "ATOMIC AGENTS EXAMPLES",
        "This file contains all example implementations using the Atomic Agents framework.",
        "Each example includes its README documentation and complete source code.",
    )
    content += all_examples()
    content += create_section_divider("END OF DOCUMENT", 1)
    return content


def generate_full_content() -> str:
    """Generate the comprehensive llms-full.txt content."""
    content = document_header(
        "ATOMIC AGENTS - COMPREHENSIVE DOCUMENTATION, SOURCE CODE, AND EXAMPLES",
        "This file contains the complete documentation, source code, and examples for the Atomic Agents framework.",
    )
    content += "\nTable of Contents:\n"
    content += "1. Documentation\n"
    content += "2. Atomic Agents Source Code\n"
    content += "3. Atomic Examples\n"

    content += create_section_divider("DOCUMENTATION", 1)
    content += "This section contains the full documentation built from the docs folder.\n\n"
    content += extract_documentation_from_html()

    content += create_section_divider("ATOMIC AGENTS SOURCE CODE", 1)
    content += "This section contains the complete source code for the Atomic Agents framework.\n\n"
    content += framework_source()

    content += create_section_divider("ATOMIC EXAMPLES", 1)
    content += "This section contains all example implementations using the Atomic Agents framework.\n"
    content += "Each example includes its README documentation and complete source code.\n\n"
    content += all_examples()

    content += create_section_divider("END OF DOCUMENT", 1)
    content += "This comprehensive documentation was generated for use with AI assistants and LLMs.\n"
    content += "For the latest version, please visit: https://github.com/eigenwise/atomic-agents\n"
    return content


def generate_index(docs: Path) -> str:
    """The llms.txt index of llmstxt.org: links to the pages the toctrees list, and to the bundles."""
    intro = index_intro()
    check_names(intro)

    sections = read_docs(docs).children
    content = intro
    for section in sections:
        if section.children:
            content += f"\n## {section.title}\n\n" + "".join(page_link(page) for page in section.with_descendants())

    content += f"""
## Bundles

- [llms-full.txt]({SITE_URL}/llms-full.txt): complete documentation, framework source code, and all examples in one file
- [llms-docs.txt]({SITE_URL}/llms-docs.txt): documentation only
- [llms-source.txt]({SITE_URL}/llms-source.txt): framework source code only
- [llms-examples.txt]({SITE_URL}/llms-examples.txt): runnable example projects only

## Optional

"""
    content += "".join(page_link(section) for section in sections if not section.children)
    content += f"""- [GitHub repository]({REPOSITORY_URL}): source, issues, discussions
- [Agent skills]({REPOSITORY_URL}/tree/main/claude-plugin/atomic-agents): installable skills for coding \
assistants (`npx skills add eigenwise/atomic-agents`)
- [PyPI package](https://pypi.org/project/atomic-agents/): `pip install atomic-agents`
"""
    return content


def index_intro() -> str:
    top_level = ", ".join(f"`{name}`" for name in atomic_agents.__all__)
    context = ", ".join(f"`{name}`" for name in atomic_agents.context.__all__)
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as pyproject:
        oldest_python = tomllib.load(pyproject)["project"]["requires-python"].removeprefix(">=")

    facts = textwrap.fill(
        f"Key API facts: import from the top-level `atomic_agents` package ({top_level}) and from "
        f"`atomic_agents.context` ({context}). Agents are constructed as "
        "`AtomicAgent[InputSchema, OutputSchema](config=AgentConfig(...))` with an Instructor-wrapped client. "
        f"Every `BaseIOSchema` subclass requires a docstring. Python {oldest_python}+.",
        width=100,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return f"""# Atomic Agents

> Atomic Agents is a lightweight, modular Python framework for building agentic AI applications
> as composable, schema-driven building blocks. Built on Instructor and Pydantic: every agent is
> a typed transformer from an input schema to an output schema, with full developer control and
> no hidden abstractions. Provider-agnostic (OpenAI, Anthropic, Groq, Gemini, Ollama, and more).

{facts}
"""


def check_names(text: str) -> None:
    """Every class the text puts in backticks has to be one the framework exports."""
    exported = {*atomic_agents.__all__, *atomic_agents.context.__all__, "InputSchema", "OutputSchema"}
    named = {name for code in re.findall(r"`([^`]+)`", text) for name in re.findall(r"\b[A-Z]\w+", code)}
    if unknown := sorted(named - exported):
        sys.exit(
            f"llms.txt names {', '.join(unknown)}, which atomic_agents doesn't export. "
            "Fix index_intro() in scripts/generate_llms_files.py."
        )


def page_link(page: Page) -> str:
    summary = f": {page.summary}" if page.summary else ""
    return f"- [{page.title}]({SITE_URL}/{page.name}.html){summary}\n"


def write_to_file_and_copy(output_file: Path, content: str):
    """Write content to file and copy to HTML build directory if it exists."""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Generated {output_file.name} ({len(content):,} characters)")

    # Also copy to the HTML build directory if it exists
    html_output = DOCS_DIR / "_build" / "html" / output_file.name
    if html_output.parent.exists():
        with open(html_output, "w", encoding="utf-8") as f:
            f.write(content)
        print("  Copied to HTML build directory")


def main():
    """Generate all llms.txt files."""
    print("Generating llms.txt files...")
    print("-" * 40)

    # Generate documentation only
    print("Generating llms-docs.txt...")
    docs_content = generate_documentation_only()
    write_to_file_and_copy(OUTPUT_DOCS, docs_content)

    # Generate source code only
    print("\nGenerating llms-source.txt...")
    source_content = generate_source_code_only()
    write_to_file_and_copy(OUTPUT_SOURCE, source_content)

    # Generate examples only
    print("\nGenerating llms-examples.txt...")
    examples_content = generate_examples_only()
    write_to_file_and_copy(OUTPUT_EXAMPLES, examples_content)

    # Generate full combined file
    print("\nGenerating llms-full.txt...")
    full_content = generate_full_content()
    write_to_file_and_copy(OUTPUT_FULL, full_content)

    # Generate the spec-compliant index
    print("\nGenerating llms.txt index...")
    write_to_file_and_copy(OUTPUT_INDEX, generate_index(DOCS_DIR))

    print("\n" + "=" * 40)
    print("Successfully generated all llms.txt files!")


if __name__ == "__main__":
    main()
