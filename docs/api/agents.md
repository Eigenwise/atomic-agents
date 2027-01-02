# Agents

## Schema Hierarchy

The Atomic Agents framework uses Pydantic for schema validation and serialization. All input and output schemas follow this inheritance pattern:

```PlainText
pydantic.BaseModel
    └── BaseIOSchema
        ├── BasicChatInputSchema
        └── BasicChatOutputSchema
```

### BaseIOSchema

The base schema class that all agent input/output schemas inherit from.

```{eval-rst}
.. py:class:: BaseIOSchema

    Base schema class for all agent input/output schemas. Inherits from :class:`pydantic.BaseModel`.

    All agent schemas must inherit from this class to ensure proper serialization and validation.

    **Inheritance:**
        - :class:`pydantic.BaseModel`
```

### BasicChatInputSchema

The default input schema for agents.

```{eval-rst}
.. py:class:: BasicChatInputSchema

    Default input schema for agent interactions.

    **Inheritance:**
        - :class:`BaseIOSchema` → :class:`pydantic.BaseModel`

    .. py:attribute:: chat_message
        :type: str

        The message to send to the agent.

    Example:
        >>> input_schema = BasicChatInputSchema(chat_message="Hello, agent!")
        >>> agent.run(input_schema)
```

### BasicChatOutputSchema

The default output schema for agents.

```{eval-rst}
.. py:class:: BasicChatOutputSchema

    Default output schema for agent responses.

    **Inheritance:**
        - :class:`BaseIOSchema` → :class:`pydantic.BaseModel`

    .. py:attribute:: chat_message
        :type: str

        The response message from the agent.

    Example:
        >>> response = agent.run(input_schema)
        >>> print(response.chat_message)
```

### Creating Custom Schemas

You can create custom input/output schemas by inheriting from `BaseIOSchema`:

```python
from pydantic import Field
from typing import List
from atomic_agents import BaseIOSchema

class CustomInputSchema(BaseIOSchema):
    """The user's message, with optional context."""
    chat_message: str = Field(..., description="User's message")
    context: str = Field(None, description="Optional context for the agent")

class CustomOutputSchema(BaseIOSchema):
    """The agent's answer, with follow-up questions and a confidence score."""
    chat_message: str = Field(..., description="Agent's response")
    follow_up_questions: List[str] = Field(
        default_factory=list,
        description="Suggested follow-up questions"
    )
    confidence: float = Field(
        ...,
        description="Confidence score for the response",
        ge=0.0,
        le=1.0
    )
```

### Reusable Generic Schemas

Document a generic schema once on its declaration. Pydantic's generated
specializations retain that docstring for their JSON Schema description, while
their fields use the concrete types:

```python
from atomic_agents import BaseIOSchema

class Result[T](BaseIOSchema):
    """A validated result with a typed payload."""

    payload: T

result = Result[int](payload=42)
assert Result[int].model_json_schema()["properties"]["payload"]["type"] == "integer"
```

This also applies to nested and partially specialized generic schemas. A class
you declare yourself, including a subclass of `Result[int]`, still needs its own
non-empty docstring. Explicit JSON Schema descriptions and titles remain in
effect. Pydantic's `model_parametrized_name()` can provide a name suitable for a
provider's tool-name requirements when a specialization is used as an agent
output schema.

## Decisions

`AtomicDecision` has a model pick from the answers a schema offers and gives the probability of each. The [decisions guide](/guides/decisions) shows how to use it.

```{eval-rst}
.. automodule:: atomic_agents.agents.atomic_decision
   :members: DecisionConfig, DecisionAnswer, DecisionResult, AtomicDecision
```

## Base Agent

The `AtomicAgent` class is the foundation for building AI agents in the Atomic Agents framework. It handles chat interactions, history management, system prompts, and responses from language models.

```python
from atomic_agents import AtomicAgent, AgentConfig
from atomic_agents.context import ChatHistory, SystemPromptGenerator

# Create agent with basic configuration
agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
    config=AgentConfig(
        client=instructor.from_openai(OpenAI()),
        model="gpt-6-luna",
        history=ChatHistory(),
        system_prompt_generator=SystemPromptGenerator()
    )
)

# Run the agent
response = agent.run(user_input)

# Stream responses
for partial_response in agent.run_stream(user_input):
    print(partial_response)
```

### Configuration

The `AgentConfig` class provides configuration options:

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

A config warns you about an option it doesn't know, and `AgentConfig` also when `model` is left out. Provider settings such as `temperature` go in `model_api_parameters`. In 3.0 both are errors.

### Input/Output Schemas

Default schemas for basic chat interactions:

```python
class BasicChatInputSchema(BaseIOSchema):
    """Input from the user to the AI agent."""
    chat_message: str = Field(
        ...,
        description="The chat message sent by the user."
    )

class BasicChatOutputSchema(BaseIOSchema):
    """Response generated by the chat agent."""
    chat_message: str = Field(
        ...,
        description="The markdown-enabled response generated by the chat agent."
    )
```

### Key Methods

- `run(user_input: BaseIOSchema | dict | None = None, *, history: BaseChatHistory | None = None) -> BaseIOSchema`: Process user input and get response
- `run_stream(user_input: BaseIOSchema | dict | None = None, *, history: BaseChatHistory | None = None)`: Stream partial responses
- `run_async(user_input: BaseIOSchema | dict | None = None, *, history: BaseChatHistory | None = None) -> BaseIOSchema`: Process user input and get response, with an async client
- `run_async_stream(user_input: BaseIOSchema | dict | None = None, *, history: BaseChatHistory | None = None)`: Stream partial responses, with an async client
- `reset_history()`: Reset history to initial state
- `get_context_provider(provider_name: str)`: Get a registered context provider
- `register_context_provider(provider_name: str, provider: BaseDynamicContextProvider)`: Register a new context provider
- `unregister_context_provider(provider_name: str)`: Remove a context provider
- `get_context_token_count() -> TokenCountResult`: Get the complete context token count with an additive breakdown

### What You Can Pass

All four run methods, and those of `AtomicDecision`, take the input schema or a dict with its fields:

```python
agent.run(BasicChatInputSchema(chat_message="Where is my parcel?"))
agent.run({"chat_message": "Where is my parcel?"})
```

The dict is checked against the schema first. One that doesn't fit an `AtomicDecision` raises Pydantic's `ValidationError`, and anything else, like a string, raises a `TypeError`. Nothing is sent then.

Pydantic ignores a key it doesn't know, so a typo in the name of a field with a default goes unnoticed. Set `model_config = ConfigDict(extra="forbid")` on your schema to get an error instead.

Three things still run and give a `FutureWarning`. In 3.0 they become errors:

- A dict that doesn't fit the input schema of an agent. The model gets an empty input, `{}`, so it answers without your text. The warning names the fields that don't fit.
- An instance of another schema than the declared one.
- Something empty that isn't a schema, like `""` or `{}`. An agent runs without new input then, so leave the input out instead.

### A History for One Run

An agent remembers its earlier runs. Give a run its own `history` when it should stand alone:

```python
agent.run(user_input, history=ChatHistory())
```

The history you give holds the turn afterwards. The agent's own `history`, `messages` and `current_user_input` stay as they were. See the [memory guide](/guides/memory.md#a-run-that-stands-alone).

### Context Providers

Context providers can be used to inject dynamic information into the system prompt:

```python
from atomic_agents.context import BaseDynamicContextProvider

class SearchResultsProvider(BaseDynamicContextProvider):
    def __init__(self, title: str):
        super().__init__(title=title)
        self.results = []

    def get_info(self) -> str:
        return "\n\n".join([
            f"Result {idx}:\n{result}"
            for idx, result in enumerate(self.results, 1)
        ])

# Register with agent
agent.register_context_provider(
    "search_results",
    SearchResultsProvider("Search Results")
)
```

### Streaming Support

The agent supports streaming responses for more interactive experiences:

```python
async def chat():
    # The async methods need an agent with an async client: instructor.from_openai(AsyncOpenAI())
    async for partial_response in agent.run_async_stream(user_input):
        # Handle each chunk of the response
        print(partial_response.chat_message)
```

### History Management

The agent automatically manages conversation history through the `ChatHistory` component:

```python
# Access history
history = agent.history.get_history()

# Reset to initial state
agent.reset_history()

# Save/load history state
serialized = agent.history.dump()
agent.history.load(serialized)
```

### Token Counting

Monitor context usage with the `get_context_token_count()` method. Token counts are computed accurately on-demand by serializing the context exactly as Instructor does, including the output schema overhead. This works with any provider (OpenAI, Anthropic, Google, etc.) and supports multimodal content:

```python
# Get accurate token count at any time - always returns a result
token_info = agent.get_context_token_count()
print(f"Total tokens: {token_info.total}")
print(f"System prompt (with schema): {token_info.system_prompt} tokens")
print(f"History: {token_info.history} tokens")
print(f"Tools: {token_info.tools} tokens")
print(f"Model: {token_info.model}")

# Check context utilization if max tokens is known
if token_info.max_tokens:
    print(f"Max context: {token_info.max_tokens} tokens")
if token_info.utilization:
    print(f"Context utilization: {token_info.utilization:.1%}")
```

The breakdown is additive: `system_prompt + history + tools == total`. Request
framing is attributed to `system_prompt` when a system message is present, or to
`history` otherwise. When tools are provided without system or history messages,
`total` and `tools` report schema-only overhead and exclude request framing.

The `TokenCountResult` contains:
- `total`: LiteLLM token count for the complete serialized context; with tools but
  no messages, this is schema-only overhead and excludes request framing
- `system_prompt`: System message tokens, including request framing when a system
  message is present; in JSON modes, this also includes the output schema
- `history`: Incremental tokens added by conversation history, including request
  framing when no system message is present
- `tools`: Incremental tokens added by tool definitions in TOOLS mode
- `model`: The model name used for counting
- `max_tokens`: Maximum context window (if known)
- `utilization`: Percentage of context used (if max_tokens known)

### Custom Schemas

You can use custom input/output schemas for structured interactions:

```python
from pydantic import BaseModel, Field
from typing import List

class CustomInput(BaseIOSchema):
    """Custom input with specific fields"""
    question: str = Field(..., description="User's question")
    context: str = Field(..., description="Additional context")

class CustomOutput(BaseIOSchema):
    """Custom output with structured data"""
    answer: str = Field(..., description="Answer to the question")
    sources: List[str] = Field(..., description="Source references")

# Create agent with custom schemas
agent = AtomicAgent[CustomInput, CustomOutput](
    config=AgentConfig(
        client=client,
        model=model,
    )
)
```

For full API details:
```{eval-rst}
.. automodule:: atomic_agents.agents.atomic_agent
   :members:
   :undoc-members:
   :exclude-members: input_schema, output_schema
   :show-inheritance:
```
