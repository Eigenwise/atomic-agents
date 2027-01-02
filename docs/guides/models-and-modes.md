# Models and modes

A mode is the way Instructor asks a model to answer in your output schema: as a tool call, or through the provider's own
structured outputs. Models differ in which way they take, so a mode that works on one model can get a 400 on another.

You set the mode when you make the client, and the agent follows it. You don't need `AgentConfig(mode=...)` for that.

```python
import instructor
import openai
from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema, BasicChatOutputSchema

client = instructor.from_openai(openai.OpenAI(), mode=instructor.Mode.JSON_SCHEMA)
agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](AgentConfig(client=client, model="gpt-6.2-sol"))

print(agent.run(BasicChatInputSchema(chat_message="Hello!")).chat_message)
```

Without `mode=`, `from_openai` and `from_anthropic` ask with a tool call (`Mode.TOOLS`).

## Which mode for which model

"Live" means we called the model with these settings. "Docs" means we read it in the provider's docs and didn't call it.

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

The addresses for `base_url`:

- Gemini: `https://generativelanguage.googleapis.com/v1beta/openai/`
- Ollama: `http://localhost:11434/v1`
- OpenRouter: `https://openrouter.ai/api/v1`

## What to know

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

## When a model refuses

A refused request raises `InstructorRetryException`. The provider's own error is its cause, and the message is in the
text of both.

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
