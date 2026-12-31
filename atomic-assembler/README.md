# Atomic Assembler

`atomic` is a terminal app that copies [Atomic Forge](../atomic-forge/) tools into your project. It comes with `atomic-agents` and needs `git` on your `PATH`.

```bash
pip install atomic-agents
atomic
```

From a checkout of this repository, run `uv run atomic`.

Choose "Download Tools". The app clones the Atomic Agents repository into a temporary folder and lists the tools. Press `i` to read a tool's README, or Enter to pick it. Then choose the folder to copy it into.

The copy leaves out the tool's `pyproject.toml`, `requirements.txt`, `uv.lock` and `.coveragerc`, so install the tool's dependencies yourself.

`atomic --version` prints the version. `atomic --enable-logging` writes a log to `atomic_assembler.log` in the current folder.
