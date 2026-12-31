# LLM Providers

Atomic Agents is provider-agnostic: any Instructor-supported client works. This reference collects the wiring per provider, the correct `Mode`, roles, and example models. Read every key from environment variables.

Model IDs in this file are illustrative. Provider model names change often — check the provider's own docs or `atomic-examples/quickstart/quickstart/4_basic_chatbot_different_providers.py` for the ones the repo currently tests against.

## Contents
- Provider matrix
- OpenAI
- Anthropic
- Groq
- Ollama (local)
- Gemini
- OpenRouter
- MiniMax
- Picking a model
- `model_api_parameters` per provider
- When a model refuses
- Installation

## Provider matrix

<!-- shared: docs/guides/models-and-modes.md#Which mode for which model (table) -->
| Provider and model | Mode | How the client is made | What else it needs | Checked |
|---|---|---|---|---|
| OpenAI `gpt-6-luna` | the default, or `JSON_SCHEMA` | `from_openai(OpenAI())` | nothing | live, December 2026 |
| OpenAI `gpt-5.6-terra`, `gpt-6.1-terra`, `gpt-6.2-sol` | `JSON_SCHEMA` | `from_openai(OpenAI(), mode=Mode.JSON_SCHEMA)` | nothing | live, December 2026 |
| Claude `claude-opus-5-6`, `claude-sonnet-5-6` | `JSON_SCHEMA` | `from_anthropic(Anthropic(), mode=Mode.JSON_SCHEMA)` | `max_tokens`. No `temperature`, no thinking budget | docs, December 2026 |
| Claude `claude-haiku-5-5` | `JSON_SCHEMA` or the default | `from_anthropic(Anthropic(), mode=Mode.JSON_SCHEMA)` | `max_tokens` | docs, December 2026 |
| Gemini, Google's SDK | `JSON` or `TOOLS` | `from_genai(genai.Client(), mode=Mode.JSON)` | `AgentConfig(assistant_role="model")` | docs, December 2026 |
| Gemini, OpenAI-compatible address | `JSON` or `JSON_SCHEMA` | `from_openai(OpenAI(base_url=..., api_key=...), mode=Mode.JSON)` | nothing | docs, December 2026 |
| Groq `openai/gpt-oss-120b` | `JSON` | `from_groq(Groq(), mode=Mode.JSON)` | nothing | docs, December 2026 |
| Ollama, on your computer | `JSON_SCHEMA` or `JSON` | `from_openai(OpenAI(base_url=..., api_key="ollama"), mode=Mode.JSON_SCHEMA)` | nothing | docs, December 2026 |
| OpenRouter | `JSON_SCHEMA` | `from_openai(OpenAI(base_url=..., api_key=...), mode=Mode.JSON_SCHEMA)` | support differs per host behind a model | docs, December 2026 |
<!-- /shared -->

MiniMax isn't in the table: `mode=Mode.JSON` through its OpenAI-compatible address, see [MiniMax](#minimax).

`assistant_role` is `"model"` for Gemini through `from_genai` and `"assistant"` everywhere else.

The mode goes on the Instructor factory, and the agent follows it. Leave `AgentConfig(mode=...)` out: it only decides how the output schema is counted in tokens, and a mode of another family than the client's logs a warning.

## OpenAI

```python
import os, instructor
from openai import OpenAI
from instructor import Mode

client = instructor.from_openai(OpenAI(api_key=os.environ["OPENAI_API_KEY"]), mode=Mode.JSON_SCHEMA)
model = "gpt-5.6-terra"
api_params = {"max_completion_tokens": 2048}
```

Without `mode=` the factory asks with a tool call (`Mode.TOOLS`). `gpt-6.2-sol` refuses that, and `gpt-5.6-terra` takes it only with `"reasoning_effort": "none"`. An agent that leaves `model` out gets that setting along with the default model.

To set how much the model reasons, add `"reasoning_effort": "low"`. To keep the reasoning across tool turns, or to use OpenAI's own tools, use the Responses API, where the setting has another name:

```python
client = instructor.from_openai(OpenAI(api_key=os.environ["OPENAI_API_KEY"]), mode=Mode.RESPONSES_TOOLS)
api_params = {"reasoning": {"effort": "low"}}
```

## Anthropic

```python
import os, instructor
from anthropic import Anthropic
from instructor import Mode

client = instructor.from_anthropic(Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]), mode=Mode.JSON_SCHEMA)
model = "claude-sonnet-5-6"        # or "claude-opus-5-6", "claude-haiku-5-5"
api_params = {"max_tokens": 4096}
```

Anthropic requires `max_tokens` for every call, so always set it in `model_api_parameters`. Opus and Sonnet 5.6 refuse a forced tool call, which is what the factory asks for without `mode=`.

## Groq

```python
import os, instructor
from groq import Groq
from instructor import Mode

client = instructor.from_groq(Groq(api_key=os.environ["GROQ_API_KEY"]), mode=Mode.JSON)
model = "openai/gpt-oss-120b"
api_params = {"max_tokens": 2048}
```

Groq doesn't support tool calls for all models, and its structured outputs don't stream. `Mode.JSON` does both.

## Ollama (local)

```python
import instructor
from openai import OpenAI
from instructor import Mode

client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=Mode.JSON_SCHEMA,
)
model = "llama3.1"      # any model pulled with `ollama pull`
api_params = {"max_tokens": 2048}
```

No API key is needed. The literal `"ollama"` string satisfies the OpenAI SDK.

## Gemini

```python
import os, instructor
import google.genai
from instructor import Mode

client = instructor.from_genai(
    google.genai.Client(api_key=os.environ["GEMINI_API_KEY"]),
    mode=Mode.JSON,
)
model = "gemini-3.5-flash-lite"
api_params = {}
# In AgentConfig: assistant_role="model"
```

Gemini is the only provider where `assistant_role` must be `"model"`. Forgetting this causes silent role confusion in multi-turn chats.

## OpenRouter

```python
import os, instructor
from openai import OpenAI
from instructor import Mode

client = instructor.from_openai(
    OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]),
    mode=Mode.JSON_SCHEMA,
)
model = "mistralai/ministral-8b-2512"   # OpenRouter's model id syntax: provider/model
api_params = {"max_tokens": 2048}
```

OpenRouter is a gateway to many providers via the OpenAI-compatible protocol. Which modes work differs per host behind a model.

## MiniMax

```python
import os, instructor
from openai import OpenAI
from instructor import Mode

client = instructor.from_openai(
    OpenAI(base_url="https://api.minimax.io/v1", api_key=os.environ["MINIMAX_API_KEY"]),
    mode=Mode.JSON,
)
model = "MiniMax-M3.1-Flash"   # default; "MiniMax-M3" is the alternative text model
api_params = {"max_tokens": 2048}
```

## Picking a model

- **Drafting / simple chat**: `gpt-5.6-terra`, `claude-haiku-5-5`, or `openai/gpt-oss-120b` on Groq for cost.
- **Tool use, multi-agent routing**: `gpt-6.2-sol` or `claude-sonnet-5-6`.
- **Hardest reasoning**: `claude-opus-5-6` or `gpt-6.2-sol`.
- **Local / offline**: Ollama with `llama3.1` or a code-specialized variant.

The framework is indifferent to provider choice: schemas and hooks behave the same. Swap `model` and the provider wiring, leave the rest alone.

## `model_api_parameters` per provider

Common keys:

- `max_tokens`: Anthropic requires it. OpenAI's reasoning models refuse it on Chat Completions: use `max_completion_tokens` there.
- `temperature`: not on Claude Opus and Sonnet 5.6. `gpt-5.6-terra` takes it only together with `"reasoning_effort": "none"`.
- `top_p`: most providers.
- `reasoning_effort`: OpenAI reasoning models only. `gpt-6.2-sol` doesn't take `"none"`.
- `frequency_penalty`, `presence_penalty`: OpenAI/OpenRouter.

Unknown keys are forwarded verbatim; the provider raises if it dislikes them.

## When a model refuses

A refused request raises Instructor's `InstructorRetryException`, with the provider's own error as its cause.

<!-- shared: docs/guides/models-and-modes.md#When a model refuses (table) -->
| The message says | What to change |
|---|---|
| `function tools conflict with the default 'reasoning_effort'` | Use `Mode.JSON_SCHEMA` |
| `'reasoning_effort' does not support 'none' with this model` | Remove `reasoning_effort: none` and use `Mode.JSON_SCHEMA` |
| `tool_choice: type "tool" and "any" are not supported for this model` (Claude, from their docs) | Use `Mode.JSON_SCHEMA` |
| `'max_tokens' is not supported with this model` | Use `max_completion_tokens` |
| `Arbitrary mapping schemas are not supported by OpenAI strict mode` | Use a list of pairs, or set `strict: False` |
| `'uri' is not a valid format` | Set `strict: False`, or type the field as `str` |
| `Invalid schema for response_format ... Extra required key` (`RESPONSES_TOOLS`) | Use a list of pairs |
| `Responses.create() got an unexpected keyword argument 'reasoning_effort'` | Pass `{"reasoning": {"effort": ...}}` |
| `Missing required arguments; Expected either ('max_tokens', ...` (Claude) | Add `max_tokens` |
| `additionalProperties is not supported in the Gemini API` | Use a list of pairs |
<!-- /shared -->

## Installation

Instructor brings the OpenAI SDK, which OpenAI, Ollama, OpenRouter and MiniMax use. The others need an extra:

<!-- shared: version floors -->
```toml
# pyproject.toml
[project]
dependencies = [
    "atomic-agents>=2.17",
    "instructor>=1.18.0,<2",     # or instructor[anthropic], [groq], [google-genai]
]
```
<!-- /shared -->
