"""Run the Python in README.md from top to bottom, the way somebody pastes it into one file."""

from document_examples import OfflineOpenAI, REPOSITORY, python_blocks, run_as_one_file
import openai

README = REPOSITORY / "README.md"


def test_every_python_example_in_the_readme_runs(monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", OfflineOpenAI)
    blocks = python_blocks(README)
    assert blocks

    run_as_one_file(blocks, README)
