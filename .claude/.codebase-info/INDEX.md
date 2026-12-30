# Codebase Map — Atomic Agents

*Last Updated: 2026-11-17*

Atomic Agents is a lightweight, modular Python framework for building agentic AI applications as
composable, schema-driven building blocks (built on Instructor + Pydantic). This repository is a
`uv`-workspace **monorepo**: the core framework, a TUI tool installer, a tool library, and examples.

**Stack:** Python ≥3.12 · Instructor · Pydantic v2 · LiteLLM · MCP · Textual · uv + Hatchling · Pyright · `VideoURL` multimodal content · optional OpenTelemetry tracing (GenAI attributes; Phoenix/OpenInference optional)
**Shape:** Monorepo — `atomic-agents/` (core lib) · `atomic-assembler/` (CLI) · `atomic-forge/` (tools) · `atomic-examples/` (examples)
**Package:** `atomic-agents` (version: `[project].version` in the root `pyproject.toml`) · core import package is `atomic_agents`

## Documents

| Document | What's inside |
|----------|---------------|
| [architecture.md](./architecture.md) | Framework + monorepo architecture, the agent run lifecycle |
| [tech-landscape.md](./tech-landscape.md) | Languages, libraries, build/release, infra |
| [directory-structure.md](./directory-structure.md) | Annotated monorepo tree |
| [entry-points.md](./entry-points.md) | Library API, the `atomic` CLI, examples |
| [modules.md](./modules.md) | Core package modules + the monorepo subprojects |
| [communication.md](./communication.md) | LLM providers, MCP, hooks, tool fetching |
| [dependencies.md](./dependencies.md) | Categorized packages |
| [patterns.md](./patterns.md) | Atomicity, schema-driven I/O, context providers, testing |
| [coding-style.md](./coding-style.md) | Formatting, linting, naming conventions |
| [onboarding.md](./onboarding.md) | Setup with uv, tests, docs, common tasks |

## How to use this map

- New here? Read `onboarding.md`, then `architecture.md`.
- Building or maintaining an agent? `patterns.md` + `modules.md` + `entry-points.md`.
- Adding a tool? `modules.md` (atomic-forge section) + `patterns.md`.
- The project's own design *philosophy* lives in `AGENTS.md` at the repo root (imported by
  `CLAUDE.md`); this map is its structural, navigational complement.

## Reference status

These notes describe an earlier snapshot of the project. Verify paths and commands
against the source and `AGENTS.md` before using them.
