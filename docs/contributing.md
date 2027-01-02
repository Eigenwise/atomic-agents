# Contributing

Found a bug? [Open an issue](https://github.com/eigenwise/atomic-agents/issues) with the code that shows it and the whole error. Want to repair or add something yourself? Read "What gets reviewed" below first, so you don't build something for nothing.

## Set it up

You need Git, Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). Fork the repository on GitHub, then:

```bash
git clone https://github.com/YOUR_USERNAME/atomic-agents.git
cd atomic-agents
uv sync
git checkout -b your-branch
```

`uv sync` installs the framework with everything to test it. `uv sync --all-packages` adds all examples and Forge tools.

## Where things are

| Folder | What's in it |
| --- | --- |
| `atomic-agents/` | The framework, with its tests |
| `atomic-assembler/` | The `atomic` command, which downloads Forge tools |
| `atomic-examples/` | The examples, each a small project of its own |
| `atomic-forge/` | The Forge tools, each a small project of its own |
| `docs/` | This site |

To run something in one of those small projects, name it:

```bash
uv run --package quickstart python atomic-examples/quickstart/quickstart/1_0_basic_chatbot.py
```

## Before you open a pull request

```bash
uv run black atomic-agents atomic-assembler atomic-examples atomic-forge
uv run flake8 --extend-exclude=.venv atomic-agents atomic-assembler atomic-examples atomic-forge
uv run pytest atomic-agents
```

GitHub runs the same checks on your pull request. `uv run pre-commit install` lets Black and Flake8 run on every commit.

- Repairing something? Add a test that fails without your change.
- Adding something? Add tests for what it does and for what can go wrong, and cover all of the new code. `uv run pytest --cov=atomic_agents atomic-agents` lists the lines no test reaches.
- Give public functions type hints and a docstring in [Google's style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings).
- Change the docs along with the code. `cd docs && uv run sphinx-build -b html . _build/html` builds this site on your computer.
- The skills of the Claude Code plugin repeat some facts from the docs and the code. `uv run python scripts/sync_shared_facts.py` copies them over. A test fails when you forget it.
- Say in the pull request what changes and why, and link the issue it's about.

## What gets reviewed

Review time is the scarce resource here, so a few rules keep the queue workable:

- **Keep at most 5 pull requests open at a time.** Wait for those to be reviewed before opening more. Pull requests
  beyond the limit may be closed without review, and you are welcome to reopen them once your queue is shorter.
- **Group related fixes.** Several fixes to the same module or tool belong in one pull request. Don't open separate
  pull requests that edit the same lines, because they can't all merge.
- **A bug fix needs a trigger a user can hit.** Say which real input, provider, server or library version produces the
  problem. A fix for a state that only a hand-built test can reach is usually declined.
- **Features and performance changes start with an issue.** A performance pull request needs a measurement that shows
  the problem matters at a realistic size.

## Proposing a tool for the Forge

Open an issue with the **Propose a tool** form and wait for a yes before you write the code.

The Forge has several tools for the same job on purpose, so people can pick their own provider. Small providers are as welcome as big ones, and it can be your own company's. Three things count:

1. **It works.** Run it once for real and put what came back in the pull request.
2. **Somebody keeps it up.** Name who answers here when it breaks. A broken tool that nobody repairs goes out again.
3. **You can try it without paying.** A free plan or some free credit is enough. Say so in the README when it needs a card first.

The examples stay lean: one search, and a pointer to the Forge for the others. Please don't add another provider to an example. [Models and modes](guides/models-and-modes.md) shows how to use any provider or router that speaks the OpenAI API.

## Making a tool for the Forge

The [tools guide](guides/tools.md) shows how to write a tool, and [the folder layout](https://github.com/eigenwise/atomic-agents/blob/main/atomic-forge/guides/tool_structure.md) shows which files it needs. This is the smallest one:

```python
from pydantic import Field

from atomic_agents import BaseIOSchema, BaseTool


class MyToolInputSchema(BaseIOSchema):
    """An integer to double."""

    value: int = Field(..., description="Integer to double.")


class MyToolOutputSchema(BaseIOSchema):
    """The doubled integer."""

    doubled: int = Field(..., description="Twice the input value.")


class MyTool(BaseTool[MyToolInputSchema, MyToolOutputSchema]):
    def run(self, params: MyToolInputSchema) -> MyToolOutputSchema:
        return MyToolOutputSchema(doubled=params.value * 2)
```

The model reads the docstrings and descriptions, so say there what the tool does. Its test goes in `tests/test_my_tool.py`:

```python
from tool.my_tool import MyTool, MyToolInputSchema


def test_my_tool():
    result = MyTool().run(MyToolInputSchema(value=3))

    assert result.doubled == 6
```

Run it from the tool's own folder with `uv run pytest`. The README of the tool says how to use it, which settings and dependencies it has and what it does when something fails.

## Working with a coding assistant

[`AGENTS.md`](https://github.com/eigenwise/atomic-agents/blob/main/AGENTS.md) tells an assistant how this repository works. Cursor, Windsurf, Cline, Continue and Claude Code read it by themselves. Aider gets it through `.aider.conf.yml`.

To teach your assistant to build *with* Atomic Agents, install [the skills](https://github.com/eigenwise/atomic-agents#working-with-a-coding-assistant) in your own project.

## Questions

Ask on [Discord](https://discord.gg/J3W9b5AZJR), [Reddit](https://www.reddit.com/r/AtomicAgents/) or in the [discussions](https://github.com/eigenwise/atomic-agents/discussions).
