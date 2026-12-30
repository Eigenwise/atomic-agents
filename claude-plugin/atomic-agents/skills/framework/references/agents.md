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

async_client = instructor.from_openai(openai.AsyncOpenAI())
async_agent = AtomicAgent[MyInput, MyOutput](
    config=AgentConfig(client=async_client, model="gpt-5.6-terra", model_api_parameters={"reasoning_effort": "none"})
)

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
info.total            # total tokens in the next request
info.system_prompt    # system-prompt tokens
info.history          # history tokens
info.tools            # tokens consumed by tool definitions (TOOLS modes)
info.model            # tokenizer/model the count was computed against
info.max_tokens       # model's max context (None if unknown)
info.utilization      # float in [0, 1], or None
```

Use this to gate long operations or decide when to summarize history. LiteLLM does the counting, for any model it knows.

## History and hooks

History and hooks are large enough that each has its own reference:

- **[memory.md](memory.md)** — `ChatHistory` turn model, persistence (`dump()` / `load()`), `copy()`, `delete_turn_id()`, multimodal content, multi-agent patterns (shared, independent, agent-to-agent, supervisor).
- **[hooks.md](hooks.md)** — the five events (`parse:error`, `completion:kwargs`, `completion:response`, `completion:error`, `completion:last_attempt`), retry patterns, telemetry, production logging.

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
