"""The files made for language models, from the built docs, the framework and the examples."""

import pytest

# Docs tooling: in the development dependencies, absent where only the runtime floors are installed.
pytest.importorskip("markdownify")

import generate_llms_files  # noqa: E402

import atomic_agents  # noqa: E402
import atomic_agents.context  # noqa: E402


def test_a_missing_docs_build_stops_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(generate_llms_files, "SINGLEHTML_DIR", tmp_path)

    with pytest.raises(SystemExit, match="make singlehtml"):
        generate_llms_files.extract_documentation_from_html()


def test_a_docs_build_without_a_main_part_stops_the_run(monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text("<html><body>moved</body></html>", encoding="utf-8")
    monkeypatch.setattr(generate_llms_files, "SINGLEHTML_DIR", tmp_path)

    with pytest.raises(SystemExit, match='role="main"'):
        generate_llms_files.extract_documentation_from_html()


@pytest.mark.parametrize(
    ("directory", "make_the_part"),
    [("FRAMEWORK_DIR", "framework_source"), ("ATOMIC_EXAMPLES_DIR", "all_examples")],
)
def test_an_empty_input_folder_stops_the_run(directory, make_the_part, monkeypatch, tmp_path):
    monkeypatch.setattr(generate_llms_files, directory, tmp_path)

    with pytest.raises(SystemExit, match="Nothing to read"):
        getattr(generate_llms_files, make_the_part)()


def docs_with(tmp_path, **pages):
    for name, text in pages.items():
        page = tmp_path / f"{name.replace('__', '/')}.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(text, encoding="utf-8")
    return tmp_path


def toctree(*entries):
    return "```{toctree}\n:maxdepth: 2\n\n" + "\n".join(entries) + "\n```\n"


HOME = "# Home\n\n" + toctree("guides/index", "contributing")
GUIDES = "# User Guide\n\nThe guides. More.\n\n" + toctree("quickstart")
QUICKSTART = "# Quickstart\n\n**See also:**\n\n- a list\n\nWrite your *first* agent. Then more.\n"


def test_the_index_lists_the_pages_of_the_toctrees_with_their_titles(tmp_path):
    docs = docs_with(
        tmp_path, index=HOME, guides__index=GUIDES, guides__quickstart=QUICKSTART, contributing="# Contributing\n"
    )

    index = generate_llms_files.generate_index(docs)

    assert f"## User Guide\n\n- [User Guide]({generate_llms_files.SITE_URL}/guides/index.html): The guides.\n" in index
    assert f"- [Quickstart]({generate_llms_files.SITE_URL}/guides/quickstart.html): Write your first agent.\n" in index
    assert f"## Optional\n\n- [Contributing]({generate_llms_files.SITE_URL}/contributing.html)\n" in index


@pytest.mark.parametrize(
    ("pages", "message"),
    [
        ({"guides__new": "# New\n"}, "guides/new.md is in no toctree.*for example docs/guides/index.md"),
        ({"guides__index": GUIDES.replace("quickstart", "gone")}, "guides/index.md lists gone"),
        ({"guides__quickstart": "No heading.\n"}, "guides/quickstart.md has no '# ' title"),
    ],
)
def test_the_index_refuses_docs_it_would_list_wrongly(pages, message, tmp_path):
    complete = {"index": HOME, "guides__index": GUIDES, "guides__quickstart": QUICKSTART, "contributing": "# Contributing\n"}
    docs = docs_with(tmp_path, **complete | pages)

    with pytest.raises(SystemExit, match=message):
        generate_llms_files.generate_index(docs)


def test_the_index_names_every_public_class_of_the_framework():
    index = generate_llms_files.generate_index(generate_llms_files.DOCS_DIR)

    for name in atomic_agents.__all__ + atomic_agents.context.__all__:
        assert f"`{name}`" in index
    assert "guides/observability.html" in index
    assert "examples/mcp_agent.html" in index


def test_the_index_refuses_a_name_the_framework_no_longer_has(monkeypatch):
    monkeypatch.setattr(atomic_agents, "__all__", [name for name in atomic_agents.__all__ if name != "AgentConfig"])

    with pytest.raises(SystemExit, match="AgentConfig"):
        generate_llms_files.generate_index(generate_llms_files.DOCS_DIR)


def test_the_source_bundle_holds_the_package_and_no_tests():
    source = generate_llms_files.framework_source()

    assert "### File: atomic-agents/atomic_agents/agents/atomic_agent.py" in source
    assert "### File: atomic-agents/tests/" not in source


def test_an_example_keeps_the_readme_of_a_project_inside_it():
    examples = generate_llms_files.all_examples()

    assert "### File: atomic-examples/mcp-agent/example-mcp-server/README.md" in examples
    assert "### File: atomic-examples/mcp-agent/README.md" not in examples


def test_the_docs_read_as_text(monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text(
        '<div role="main"><h1>Hooks<a class="headerlink" href="#hooks" title="Link to this heading">#</a></h1>'
        '<p>See <a class="reference internal" href="index.html#retries">retries</a> and '
        '<a href="https://example.com/docs">the site</a>.</p>'
        '<div class="highlight-python notranslate"><div class="highlight"><pre>agent.run()\n</pre></div></div></div>',
        encoding="utf-8",
    )
    monkeypatch.setattr(generate_llms_files, "SINGLEHTML_DIR", tmp_path)

    text = generate_llms_files.extract_documentation_from_html()

    assert "Link to this heading" not in text
    assert "See retries and [the site](https://example.com/docs)." in text
    assert "```python\nagent.run()" in text
