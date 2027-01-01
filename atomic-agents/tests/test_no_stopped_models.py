"""Keep the names of stopped models out of what people copy.

A name goes on the list once its provider gives it a stop date:

- https://developers.openai.com/api/docs/deprecations
- https://platform.claude.com/docs/en/about-claude/model-deprecations
- https://ai.google.dev/gemini-api/docs/deprecations
- https://console.groq.com/docs/deprecations
- https://platform.minimax.io/docs/faq/models
"""

from pathlib import Path
import re
import subprocess

from document_examples import REPOSITORY

STOPPED_MODEL = re.compile(
    "|".join(
        [
            r"gpt-3\.5",
            r"gpt-4",
            r"gpt-5(?![.\d])",
            r"gpt-5\.1",
            r"\bo1\b",
            r"\bo3\b",
            r"\bo4-mini\b",
            r"claude[- ]3",
            r"claude-(?:opus|sonnet)-4-(?:0|20\d{6})",
            r"claude-opus-4-[15]",
            r"claude-sonnet-4-5",
            r"gemini-pro\b",
            r"gemini-1\.",
            r"gemini-2\.0",
            r"gemini-2\.5-(?:pro|flash)(?!-lite)",
            r"llama-3\.3-70b-versatile",
            r"llama-3\.1-8b-instant",
            r"MiniMax-M2\.[57]",
        ]
    ),
    re.IGNORECASE,
)
WHAT_PEOPLE_COPY_FROM = [
    "README.md",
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


def test_no_stopped_model_is_named_where_people_copy_from():
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--", *WHAT_PEOPLE_COPY_FROM], cwd=REPOSITORY, capture_output=True, text=True, check=True
    )
    text_files = [name for name in listing.stdout.split("\0") if Path(name).suffix in TEXT_SUFFIXES]
    assert text_files

    mentions = [
        f"{name}:{number}: {mention.group()}"
        for name in text_files
        for number, line in enumerate((REPOSITORY / name).read_text(encoding="utf-8").splitlines(), start=1)
        for mention in STOPPED_MODEL.finditer(line)
    ]

    assert mentions == []
