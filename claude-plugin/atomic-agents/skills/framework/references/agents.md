# Agents (`AtomicAgent` + `AgentConfig`)

## Contents
- Config anatomy
- Creating the agent (generics)
- Execution modes (sync, async, streaming)
- Token counting
- History and hooks (deep dives)
- Registering context providers
- Common mistakes

## Config anatomy

```python
from atomic_agents import AgentConfig
from atomic_agents.context import ChatHistory, SystemPromptGenerator

config = AgentConfig(
    client=client,                      # required: instructor-wrapped client
    model="gpt-5.6-terra",                 # the default when left out
    history=ChatHistory(),              # optional: the agent makes its own when you leave it out
    system_prompt_generator=SystemPromptGenerator(
        background=["You are a concise research assistant."],
        steps=["Understand the question.", "Search memory.", "Answer directly."],
        output_instructions=["Reply under 100 words.", "Cite sources when used."],
    ),
    system_role="system",               # None = no system prompt sent
    assistant_role="assistant",         # "model" for Gemini through instructor.from_genai
    tool_result_role=None,              # auto-detected; override for odd providers
    model_api_parameters={"reasoning_effort": "none", "temperature": 0.2, "max_completion_tokens": 2048},
)
```

The mode belongs on the Instructor factory, for example `instructor.from_openai(..., mode=Mode.JSON)`: that decides what gets sent. `AgentConfig.mode` defaults to `None`, follows the client and only changes how tokens are counted. Leave it out. See `providers.md` for the per-provider matrix.

Gemini through `instructor.from_genai` needs `assistant_role="model"` and raises `Unsupported role: assistant` without it. Through OpenAI-compatible clients the default works.

Every field:

<!-- shared: AgentConfig fields -->
| Field | Default | What it does |
|---|---|---|
| `client` | required | Client for interacting with the language model. |
| `name` | `None` | Stable name for this agent in logs and traces, for example the role it plays. Defaults to the class name. |
| `model` | `"gpt-5.6-terra"` | The model to use for generating responses. When left out, an OpenAI client in TOOLS mode also sends reasoning_effort='none', unless model_api_parameters sets it: OpenAI refuses the default model's tool calls on Chat Completions otherwise. |
| `history` | `None` | History component for storing chat history. Left out, each agent makes its own. One you give is used as it is, so two agents made from this config share it. |
| `system_prompt_generator` | `None` | Component for generating system prompts. Left out, each agent makes its own SystemPromptGenerator. One you give is used as it is, so two agents made from this config share it, and the context providers registered on it. |
| `context_placement` | `"system_prompt"` | Where the context providers' text goes. 'system_prompt' puts it at the end of the system prompt. With 'newest_message' it goes along with the newest user message, so a provider whose text changes doesn't stop the earlier chat from being read from the model provider's cache. |
| `system_role` | `"system"` | The role of the system in the conversation. None means no system prompt. |
| `assistant_role` | `"assistant"` | The role of the assistant in the conversation. Use 'model' for Gemini, 'assistant' for OpenAI/Anthropic. |
| `tool_result_role` | `None` | The role to use for mid-conversation tool results and context injections. Defaults to 'user' when assistant_role is 'model' (Gemini), otherwise 'system'. Set explicitly to override auto-detection. |
| `mode` | `None` | The Instructor mode used for structured outputs (TOOLS, JSON, etc.). Drives token accounting only: modes that transmit the schema as a tool definition count it as a tool, others append it to the system message. When None, the client's mode is used; an explicit mode must agree with the client's mode on how the schema is transmitted, or a warning is logged. |
| `model_api_parameters` | `None` | Additional parameters passed to the API provider. |
| `max_context_tokens` | `None` | Positive maximum tokens for the full context (system prompt + history + tools), or None to disable trimming. When exceeded, oldest conversation turns are automatically trimmed to stay within limit. Uses LiteLLM's provider-agnostic token counter — works with any supported model. |
<!-- /shared -->

## Creating the agent

Generics carry runtime information — write the types explicitly:

```python
from atomic_agents import AtomicAgent

agent = AtomicAgent[MyInput, MyOutput](config=config)
```

The PEP 695 generic parameters are the source of truth for both the agent and `BaseTool`. Do not set `input_schema` / `output_schema` class attributes as well — the properties read the generic parameters from the instance.

## Execution modes

```python
# Sync single-shot
out: MyOutput = agent.run(MyInput(...))

# Sync, no new user input — rerun over existing history (see memory.md)
out = agent.run()

# Sync streaming — yields progressively-filled partials
for partial in agent.run_stream(MyInput(...)):
    ...
```

The async calls need an async client, a sync one raises:

```python
import instructor, openai
from atomic_agents import AgentConfig, AtomicAgent

async_client = instructor.from_openai(openai.AsyncOpenAI(), mode=instructor.Mode.JSON_SCHEMA)
async_agent = AtomicAgent[MyInput, MyOutput](config=AgentConfig(client=async_client, model="gpt-5.6-terra"))

# Async single-shot
out = await async_agent.run_async(MyInput(...))

# Async streaming
async for partial in async_agent.run_async_stream(MyInput(...)):
    ...
```

Streaming partials are instances of `MyOutput` with a subset of fields populated; validators fire as fields appear, so keep them cheap. Working examples: `atomic-examples/quickstart/quickstart/1_1_basic_chatbot_streaming.py` (sync) and `1_2_basic_chatbot_async_streaming.py` (async, with Rich `Live` rendering).

## Token counting

```python
info = agent.get_context_token_count()
print(info.total, info.utilization)
```

<!-- shared: TokenCountResult fields -->
| Field | What it holds |
|---|---|
| `total` | Total number of tokens in the complete message request. When tools are provided without messages, this is schema-only overhead and excludes request framing. |
| `system_prompt` | Tokens in the system messages, including request framing when a system message is present (0 otherwise). |
| `history` | Incremental tokens added by the history messages. Includes request framing when there are no system messages. |
| `tools` | Incremental tokens added by tools to the complete message request. When there are no messages, this is the schema-only token overhead. |
| `model` | The model used for tokenization. |
| `max_tokens` | Maximum context window for the model (None if unknown). |
| `utilization` | Percentage of context window used (None if max_tokens unknown). |
<!-- /shared -->

Use this to gate long operations or decide when to summarize history. LiteLLM does the counting, for any model it knows.

## History and hooks

History and hooks are large enough that each has its own reference:

- **[memory.md](memory.md)** — `ChatHistory` turn model, persistence (`dump()` / `load()`), `copy()`, `delete_turn_id()`, multimodal content, multi-agent patterns (shared, independent, agent-to-agent, supervisor).
- **[hooks.md](hooks.md)** — every event and what its handler gets, retry patterns, telemetry, production logging.

Short recap for inline use:

```python
# History
history = ChatHistory()
agent.run(BasicChatInputSchema(chat_message="Question 1"))
agent.run(BasicChatInputSchema(chat_message="Question 2"))   # accumulates
agent.reset_history()

# Hooks
def on_parse_error(error): ...
agent.register_hook("parse:error", on_parse_error)
```

Full working hooks example: `atomic-examples/hooks-example/hooks_example/main.py`.

## Registering context providers

```python
from atomic_agents.context import BaseDynamicContextProvider

class UserCtx(BaseDynamicContextProvider):
    def __init__(self):
        super().__init__(title="User Context")
        self.name = ""

    def get_info(self) -> str:
        return f"Current user: {self.name or 'anonymous'}"

agent.register_context_provider("user", UserCtx())
agent.get_context_provider("user").name = "Alice"   # dynamic update before next run
```

See `context-providers.md` for patterns (RAG, time, session, cached database schema).

## Common mistakes

- Forgetting to wrap the client with `instructor.from_*` — `AgentConfig` refuses it with a `ValidationError`.
- Passing a raw Pydantic `BaseModel` as an input/output type — must be `BaseIOSchema`.
- Using `assistant_role="assistant"` with `instructor.from_genai` — it needs `"model"`.
- Setting `AgentConfig.mode` to switch how a provider is called. It doesn't: set the mode on the Instructor factory.
- Unbounded `ChatHistory` in a long-running service — set `max_context_tokens` on `AgentConfig` or `max_messages` on the history.
