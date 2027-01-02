"""Keep the model names that people copy on the ones in current_models.toml."""

from pathlib import Path
import re
import subprocess
import tomllib

import pytest

from document_examples import REPOSITORY

CURRENT_MODELS = Path(__file__).with_name("current_models.toml")
WHAT_PEOPLE_COPY_FROM = [
    "README.md",
    "AGENTS.md",
    "UPGRADE_DOC.md",
    "docs",
    "guides",
    "atomic-examples",
    "atomic-forge",
    "atomic-assembler",
    "claude-plugin",
    "atomic-agents/atomic_agents",
]
TEXT_SUFFIXES = {".md", ".rst", ".py", ".toml", ".json", ".yaml", ".yml", ".txt", ".example"}
MODEL_NAME = re.compile(
    r"""(?<![\w-])(?:
        (?:chat)?gpt-(?:\d|oss)[\w.-]*(?:\ (?:Astra|Sol|Terra|Luna)\b)?
        | o[1-9](?:-(?:mini|pro|preview|deep-research|\d{4})[\w-]*)?(?![\w-])
        | text-embedding-[\w-]+
        | claude[-\ ](?:\d|(?:opus|sonnet|haiku|fable|instant)[-\ ]\d)[\w.-]*
        | claude-[a-z]+-\d[\w.-]*
        | gemini-(?:\d|pro|flash|helium)[\w.-]*
        | (?:llama|gemma|qwen|phi|grok)[-\ ]?\d[\w.-]*
        | (?:mistral|ministral|codestral|deepseek|kimi|command)-(?:\d|large|medium|small|nano|flash|chat|reasoner|r\d?|k\d)[\w.-]*
        | MiniMax-M\d[\w.-]*
    )""",
    re.IGNORECASE | re.VERBOSE,
)


def normalized(name: str) -> str:
    """One spelling for `claude-opus-5-6` and "Claude Opus 5.6"."""
    return re.sub(r"[ .]", "-", name.rstrip(".-").lower())


def allowed_names(file: str) -> set[str]:
    models = tomllib.loads(CURRENT_MODELS.read_text(encoding="utf-8"))
    kept = {exception["model"] for exception in models.pop("kept") if file in exception["files"]}
    current = {
        name
        for provider in models.values()
        for name in (provider["everyday"], provider.get("strong", provider["everyday"]), *provider.get("also_current", []))
    }
    return {normalized(name) for name in current | kept}


def refused_names(text: str, file: str) -> list[str]:
    allowed = allowed_names(file)
    return [
        f"{file}:{number}: {found.group()}"
        for number, line in enumerate(text.splitlines(), start=1)
        for found in MODEL_NAME.finditer(line)
        if normalized(found.group()) not in allowed
    ]


def test_people_only_copy_current_model_names():
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--", *WHAT_PEOPLE_COPY_FROM], cwd=REPOSITORY, capture_output=True, text=True, check=True
    )
    files = [name for name in listing.stdout.split("\0") if Path(name).suffix in TEXT_SUFFIXES]
    files = [name for name in files if Path(name).name != "CHANGELOG.md"]
    assert files

    refused = [line for file in files for line in refused_names((REPOSITORY / file).read_text(encoding="utf-8"), file)]

    assert not refused, (
        "These model names aren't in atomic-agents/tests/current_models.toml. Use one that is, or read the provider's page "
        "and put the new name there:\n" + "\n".join(refused)
    )


@pytest.mark.parametrize(
    "name",
    [
        *("gpt-3.5-turbo", "gpt-4o-mini", "gpt-5-mini", "gpt-5.1", "GPT-6 Astra"),
        *("chatgpt-4o-latest", "o1", "o3-mini", "o4-mini", "o1-2024-12-17", "o3-deep-research"),
        *("claude-3-opus-20240229", "Claude 3", "claude-opus-4-1", "claude-sonnet-4-5", "Claude Opus 5", "claude-mythos-6"),
        *("gemini-pro", "gemini-1.5-pro", "gemini-2.0-flash", "gemini-2.5-flash"),
        *("llama-3.3-70b-versatile", "llama3.1", "mistral-large-3-0", "MiniMax-M2.7"),
    ],
)
def test_an_older_model_is_refused(name):
    assert refused_names(f'model="{name}"', "README.md") == [f"README.md:1: {name}"]


@pytest.mark.parametrize(
    "text",
    [
        *("openai/gpt-6-luna", "GPT-6.2 Sol.", "Claude Opus 5.6", "groq/openai/gpt-oss-120b", "gemma4"),
        *("claude-plugin", "claude-code", "gemini-api", "llama.cpp", "o1js", "phi-losophy"),
    ],
)
def test_a_current_model_and_an_ordinary_word_are_not_refused(text):
    assert refused_names(text, "README.md") == []


def test_a_kept_name_is_only_allowed_in_its_own_files():
    assert refused_names("gpt-5.6-terra", "docs/api/agents.md") == []
    assert refused_names("gpt-5.6-terra", "README.md") == ["README.md:1: gpt-5.6-terra"]
