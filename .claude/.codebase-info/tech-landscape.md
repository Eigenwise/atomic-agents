# Technology Landscape

*Last Updated: 2026-10-21*

## Source-of-Truth Files

| Information | File |
|-------------|------|
| Package metadata, deps, console scripts | `pyproject.toml` |
| Locked dependency versions | `uv.lock` |
| Lint | `.flake8` |
| Format + git hooks | `.pre-commit-config.yaml`, `[tool.black]` in `pyproject.toml` |
| Type checking | `pyrightconfig.json` |
| Tests | `pytest.ini`, `.coveragerc` |
| CI/CD | `.github/workflows/` |
| Release | `build_and_deploy.ps1` |
| Docs build | `docs/conf.py` |

## Stack

| Layer | Technology | Notes |
|-------|------------|-------|
| Language | Python ≥3.12 | PEP 695 generics |
| Structured LLM I/O | Instructor >=1.17.0,<2 (range in 2.13.0) | provider-agnostic structured outputs |
| Data modeling | Pydantic v2 (≥2.11.4) | all schemas are Pydantic models |
| Provider / token utils | LiteLLM (≥1.50) | token counting, model metadata |
| Tool protocol | MCP — `mcp[cli]` (≥1.11,<2) | Model Context Protocol connectors |
| TUI | Textual (≥5.3,<6) | the `atomic` assembler UI |
| Console output | Rich, pyfiglet | |
| HTTP / Git | requests, GitPython | assembler fetches forge from GitHub |
| Build backend | Hatchling | `[build-system]` |
| Workspace / lock / publish | uv | `uv sync` / `uv build` / `uv publish` |
| Static type checking | Pyright | configured for the workspace `.venv` via `pyrightconfig.json` |
| Docs | Sphinx + MyST + RTD theme | + `sphinxcontrib-mermaid`, deployed to GitHub Pages |

## Infrastructure

- **CI (GitHub Actions):**
  - `code-quality.yml` — on push/PR to `main`: `quality` (`black --check` and `flake8` across all four project
    directories, and Pyright 1.1.414 on two test files that stand for a user's program); `tests` (`pytest
    --cov=atomic_agents` for the core and the assembler, on Python 3.12, 3.13 and 3.14 on Linux and 3.14 on Windows);
    `member-tests` (the tests of every Forge tool and of every example, each in its own environment);
    `fresh-install` (build the wheel, install
    it with the `observability` extra plus `opentelemetry-sdk` into a clean venv without the lockfile, prove
    `openinference` is not importable, run a real `instructor.from_openai` client over `httpx.MockTransport`
    through a tool and an agent and assert the GenAI span names, usage keys and the absence of every OpenInference
    key, then import every module under `atomic_agents`); `lowest-versions` (resolve the runtime dependencies plus
    the `observability` and `phoenix` extras with `uv pip compile --resolution lowest-direct`, install current pytest
    tooling plus `opentelemetry-instrumentation==0.51b0` compatible with the OpenTelemetry API floor, then run the
    suite). Observability tests exercise real installed discovery metadata, the auto-loader and enabled/disabled
    launcher subprocesses with local exporters; no live model/backend calls are needed.
  - `newest-versions.yml` — every Monday, and by hand: the core and assembler tests on the newest versions the ranges
    allow, installed without `uv.lock`.
  - `docs.yml` — on push to `main`: build Sphinx docs, run
    `scripts/generate_llms_files.py` (spec-compliant `llms.txt` index + `llms-*.txt`
    bundles, copied to the site root), deploy to GitHub Pages. The docs version needs
    no sync step — `docs/conf.py` reads it from the root `pyproject.toml` via `tomllib`.
- **Release:** `build_and_deploy.ps1 <major|minor|patch> [--dry]` bumps the version in
  `pyproject.toml`, then `uv sync` → `uv build` → `uv publish` (requires a `PYPI_TOKEN`).
- **Distribution:** PyPI package `atomic-agents`; the `atomic` console script ships with it.
- **No runtime infrastructure** — no database, no server, no containers. It is a library + CLI.
