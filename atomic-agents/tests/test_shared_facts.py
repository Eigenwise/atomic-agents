"""The facts the plugin shares with the docs are written from one source."""

from document_examples import REPOSITORY
import pytest
import sync_shared_facts

PAGE = """# Providers

## Matrix

Which to use, see [the hooks](hooks.md#retries) and [the API](../api/agents.md).

| Provider | Mode |
|---|---|
| OpenAI | default |

```python
model = "m"
```

### Notes

Read them.

## Next

Other.
"""
ADDRESS = sync_shared_facts.SITE_URL


@pytest.fixture
def repository(tmp_path, monkeypatch):
    (tmp_path / "docs" / "guides").mkdir(parents=True)
    (tmp_path / "docs" / "guides" / "providers.md").write_text(PAGE, encoding="utf-8")
    (tmp_path / "claude-plugin").mkdir()
    monkeypatch.setattr(sync_shared_facts, "REPOSITORY", tmp_path)
    return tmp_path


def skill_with(repository, source, current="old"):
    skill = repository / "claude-plugin" / "skill.md"
    skill.write_text(f"Before.\n\n<!-- shared: {source} -->\n{current}\n<!-- /shared -->\n\nAfter.\n", encoding="utf-8")
    return skill


def shared_content(skill):
    return sync_shared_facts.rewritten(skill).split("-->\n", 1)[1].split("\n<!-- /shared", 1)[0]


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (" (table)", "| Provider | Mode |\n|---|---|\n| OpenAI | default |"),
        (" (python)", '```python\nmodel = "m"\n```'),
    ],
)
def test_a_region_takes_one_block_of_a_section(repository, selector, expected):
    skill = skill_with(repository, f"docs/guides/providers.md#Matrix{selector}")

    assert shared_content(skill) == expected


def test_a_region_takes_a_whole_section_with_links_that_work_outside_the_docs(repository):
    content = shared_content(skill_with(repository, "docs/guides/providers.md#Matrix"))

    assert f"[the hooks]({ADDRESS}/guides/hooks.html#retries) and [the API]({ADDRESS}/api/agents.html)." in content
    assert content.endswith("### Notes\n\nRead them.")


@pytest.mark.parametrize(
    "source",
    ["docs/guides/providers.md#Gone", "docs/guides/gone.md#Matrix", "docs/guides/providers.md#Next (table)", "no such fact"],
)
def test_a_region_that_points_nowhere_names_the_file(repository, source):
    skill = skill_with(repository, source)

    with pytest.raises(SystemExit, match="claude-plugin/skill.md"):
        sync_shared_facts.rewritten(skill)


def test_a_region_without_its_end_is_not_skipped(repository):
    skill = repository / "claude-plugin" / "skill.md"
    skill.write_text("<!-- shared: framework imports -->\nold\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="without its"):
        sync_shared_facts.rewritten(skill)


def test_the_check_names_the_stale_file_and_the_repair_and_changes_nothing(repository, monkeypatch, capsys):
    skill = skill_with(repository, "docs/guides/providers.md#Matrix (table)")
    before = skill.read_text(encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["sync_shared_facts.py", "--check"])

    with pytest.raises(SystemExit, match="uv run python scripts/sync_shared_facts.py"):
        sync_shared_facts.main()

    assert "claude-plugin/skill.md" in capsys.readouterr().out
    assert skill.read_text(encoding="utf-8") == before


def test_version_floors_keep_the_text_and_replace_the_versions(repository):
    (repository / "pyproject.toml").write_text(
        '[project]\nversion = "3.4.5"\nrequires-python = ">=3.13"\ndependencies = ["instructor>=2.1,<3", "pydantic>=2.20"]\n',
        encoding="utf-8",
    )
    current = 'requires-python = ">=3.12"\n"atomic-agents>=2.7", "instructor[groq]>=1.14", "pydantic>=2"\nPython 3.12+ needed.'

    content = shared_content(skill_with(repository, "version floors", current))

    assert content == (
        'requires-python = ">=3.13"\n"atomic-agents>=3.4", "instructor[groq]>=2.1,<3", "pydantic>=2.20"\nPython 3.13+ needed.'
    )


def test_the_shared_facts_in_this_repository_are_current():
    stale = [document.relative_to(REPOSITORY).as_posix() for document in sync_shared_facts.out_of_date()]

    assert not stale, f"Repair with: {sync_shared_facts.REPAIR}"


def test_code_in_a_shared_section_is_left_as_it_is(repository):
    code = "Call `Agent[In, Out](config=x)` like so:\n\n```python\nAgent[In, Out](config=x)\n```"
    (repository / "docs" / "guides" / "providers.md").write_text(f"## Matrix\n\n{code}\n", encoding="utf-8")

    assert shared_content(skill_with(repository, "docs/guides/providers.md#Matrix")) == code


def test_a_block_from_inside_a_list_loses_the_list_indent(repository):
    page = "## Matrix\n\n1. Add it:\n\n   ```markdown\n   # Title\n     nested\n   ```\n"
    (repository / "docs" / "guides" / "providers.md").write_text(page, encoding="utf-8")

    content = shared_content(skill_with(repository, "docs/guides/providers.md#Matrix (markdown)"))

    assert content == "```markdown\n# Title\n  nested\n```"
