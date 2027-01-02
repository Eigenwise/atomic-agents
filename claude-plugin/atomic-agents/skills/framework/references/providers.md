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
- What to know
- When a model refuses
- Installation

## Provider matrix

<!-- shared: docs/guides/models-and-modes.md#Which mode for which model (table) -->
| Provider and model | Mode | How the client is made | What else it needs | Checked |
|---|---|---|---|---|
| OpenAI `gpt-6-luna` | the default, or `JSON_SCHEMA` | `from_openai(OpenAI())` | nothing | live, December 2026 |
| OpenAI `gpt-6.2-sol`, `gpt-6.1-terra` | `JSON_SCHEMA` | `from_openai(OpenAI(), mode=Mode.JSON_SCHEMA)` | nothing | live, December 2026 |
| Claude `claude-opus-5-6`, `claude-sonnet-5-6` | `JSON_SCHEMA` | `from_anthropic(Anthropic(), mode=Mode.JSON_SCHEMA)` | `max_tokens`. No `temperature`, no thinking budget | live, January 2027 |
| Claude `claude-haiku-5-5` | `JSON_SCHEMA` or the default | `from_anthropic(Anthropic(), mode=Mode.JSON_SCHEMA)` | `max_tokens` | live, January 2027 |
| Gemini, Google's SDK | `JSON` or `TOOLS` | `from_genai(genai.Client(), mode=Mode.JSON)` | `AgentConfig(assistant_role="model")` | live, January 2027 |
| Gemini, OpenAI-compatible address | `JSON` or `JSON_SCHEMA` | `from_openai(OpenAI(base_url=..., api_key=...), mode=Mode.JSON)` | nothing | docs, December 2026 |
| Groq `openai/gpt-oss-120b` | `JSON` | `from_groq(Groq(), mode=Mode.JSON)` | nothing | docs, December 2026 |
| Ollama, on your computer | `JSON_SCHEMA` or `JSON` | `from_openai(OpenAI(base_url=..., api_key="ollama"), mode=Mode.JSON_SCHEMA)` | nothing | docs, December 2026 |
| OpenRouter | `JSON_SCHEMA` | `from_openai(OpenAI(base_url=..., api_key=...), mode=Mode.JSON_SCHEMA)` | support differs per host behind a model | docs, December 2026 |
| OpenAI `gpt-5.6-terra`, an older model | `JSON_SCHEMA` | `from_openai(OpenAI(), mode=Mode.JSON_SCHEMA)` | nothing | live, December 2026 |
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
model = "gpt-6-luna"
api_params = {"max_completion_tokens": 2048}
```

Without `mode=` the factory asks with a tool call (`Mode.TOOLS`). `gpt-6-luna` takes that, and `gpt-6.2-sol` refuses it. An agent that leaves `model` out runs on `gpt-5.6-terra`, and gets the `"reasoning_effort": "none"` that model needs for a tool call.

To set how much the model reasons, or to use OpenAI's Responses API, see [Reasoning](#reasoning).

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

Groq doesn't support tool calls for all models. For `Mode.JSON` or its structured outputs, see [Streaming at Groq](#streaming-at-groq).

## Ollama (local)

```python
import instructor
from openai import OpenAI
from instructor import Mode

client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=Mode.JSON_SCHEMA,
)
model = "gemma4"        # any model pulled with `ollama pull`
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

Gemini is the only provider where `assistant_role` must be `"model"`. Without it a run raises `Unsupported role: assistant` as soon as the history holds an answer.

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
model = "MiniMax-M3.1-Flash"   # default; "MiniMax-M4" is the stronger model
api_params = {"max_tokens": 2048}
```

## Picking a model

- **Drafting / simple chat**: `gpt-6-luna`, `claude-haiku-5-5`, or `openai/gpt-oss-120b` on Groq for cost.
- **Tool use, multi-agent routing**: `gpt-6.2-sol` or `claude-sonnet-5-6`.
- **Hardest reasoning**: `claude-opus-5-6` or `gpt-6.2-sol`.
- **Local / offline**: Ollama with `gemma4` or a code-specialized variant.

The framework is indifferent to provider choice: schemas and hooks behave the same. Swap `model` and the provider wiring, leave the rest alone.

## What to know

`model_api_parameters` goes to the provider as it is, and the provider raises when it doesn't take a key.

<!-- shared: docs/guides/models-and-modes.md#What to know -->
### A free dictionary in your schema

A field like `dict[str, str]` has no fixed keys, and providers handle that badly:

- **OpenAI** with `JSON_SCHEMA`: Instructor raises a `ValueError` before anything is sent. Set
  `model_api_parameters={"strict": False}` (tried on `gpt-6.2-sol`). `RESPONSES_TOOLS` refuses the field even with that.
- **Claude** with `JSON_SCHEMA`: you get no error, and the dictionary comes back empty. `strict: False` changes nothing.
- **Gemini**, Google's SDK: the request is refused.

A list of pairs works in all of these:

```python
from atomic_agents import BaseIOSchema


class Label(BaseIOSchema):
    """One label."""

    name: str
    value: str


class LabelledAnswer(BaseIOSchema):
    """An answer with its labels."""

    answer: str
    labels: list[Label]
```

The same goes for an MCP tool that takes a free-form object. On OpenAI it fails in `JSON_SCHEMA` and `RESPONSES_TOOLS`, and
works in `Mode.JSON`.

`JSON_SCHEMA` on OpenAI also makes every optional field required. The model can still answer `null`.

### URL fields

OpenAI's strict mode refuses a `HttpUrl` field, because it doesn't take the `uri` format. Set
`model_api_parameters={"strict": False}` (tried on `gpt-6.2-sol` and `gpt-5.6-terra`, December 2026), or type the field as
`str`.

### `max_tokens` and `max_completion_tokens`

Claude requires `max_tokens`. `gpt-6-luna` and `gpt-6.2-sol` refuse it on Chat Completions and want
`max_completion_tokens`. Both go in `AgentConfig(model_api_parameters=...)`.

### `temperature`

`gpt-6-luna` takes a `temperature`, in the default mode and in `JSON_SCHEMA` (tried January 2027). `gpt-6.2-sol` only takes
1, so leave it out there.

On the older `gpt-5.6-terra`, a `temperature` only goes together with `"reasoning_effort": "none"`, in `JSON_SCHEMA` too,
and `max_tokens` is refused as well (tried December 2026).

### Streaming at Groq

Groq's structured outputs don't stream. Use `Mode.JSON` for `run_stream()`, and `JSON_SCHEMA` only without streaming.

### Reasoning

You can leave it alone. To set how much an OpenAI model reasons with `JSON_SCHEMA`, pass
`{"reasoning_effort": "low"}`. `gpt-6.2-sol` doesn't take `"none"`.

To keep reasoning across tool turns, or to use OpenAI's own tools, use OpenAI's Responses API. The setting has another name
there, and a free dictionary doesn't work:

```python
import instructor
import openai
from atomic_agents import AgentConfig

client = instructor.from_openai(openai.OpenAI(), mode=instructor.Mode.RESPONSES_TOOLS)
config = AgentConfig(client=client, model="gpt-6.2-sol", model_api_parameters={"reasoning": {"effort": "low"}})
```

### A field for the model's reasoning

`gpt-6.2-sol` doesn't show how it thinks. Told to explain its decision-making process in a `reasoning` field, it often fills
in `[Private reasoning omitted]` (tried January 2027). Ask for what the user should read, and you get a normal sentence: "In
the 'reasoning' field, tell the user in one or two sentences why you chose this action." `gpt-6-luna` fills the field
either way.

### Token counts

`get_context_token_count()` works in every mode. It's an estimate, so don't expect the number your provider bills.
<!-- /shared -->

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
    "atomic-agents>=2.18",
    "instructor>=1.18.0,<2",     # or instructor[anthropic], [groq], [google-genai]
]
```
<!-- /shared -->
