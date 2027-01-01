# Context Providers (`BaseDynamicContextProvider`)

## Contents
- What they do
- Writing a provider
- Registering, updating, sharing
- Patterns: user, time, RAG, session, cached DB schema
- Dynamic updates inside a run loop
- Async data sources
- Context that changes in a long conversation
- Common mistakes

## What they do

A context provider injects a named, titled block into the agent's system prompt at each `run()`. The base prompt stays static; the context is what changes.

By default, registered providers come once, at the end of the system prompt, under `# EXTRA INFORMATION AND CONTEXT`, each rendered as:

```
## <provider title>
<get_info() output>
```

## Writing a provider

Subclass `BaseDynamicContextProvider`, set the title in `super().__init__`, implement `get_info()`:

```python
from atomic_agents.context import BaseDynamicContextProvider

class UserCtx(BaseDynamicContextProvider):
    def __init__(self):
        super().__init__(title="User Context")
        self.name: str = ""
        self.role: str = ""

    def get_info(self) -> str:
        if not self.name:
            return "No user is logged in."
        return f"User: {self.name} (role: {self.role})"
```

`get_info()` must return a string and must be fast — it runs on every `agent.run()`.

## Registering, updating, sharing

```python
ctx = UserCtx()
agent.register_context_provider("user", ctx)

# Update before running
ctx.name = "Alice"; ctx.role = "admin"
agent.run(...)

# Inspect / unregister
"user" in agent.system_prompt_generator.context_providers
agent.unregister_context_provider("user")
```

One provider instance can be registered with many agents — updates propagate everywhere:

```python
shared = SessionCtx()
agent_a.register_context_provider("session", shared)
agent_b.register_context_provider("session", shared)
shared.set("locale", "en-GB")   # visible to both agents
```

## Patterns

**Time**

```python
from datetime import datetime, timezone

class TimeCtx(BaseDynamicContextProvider):
    def __init__(self):
        super().__init__(title="Current Time")

    def get_info(self) -> str:
        return datetime.now(timezone.utc).isoformat()
```

**RAG retrieval**

Update outside the provider, read inside.

```python
class RAGCtx(BaseDynamicContextProvider):
    def __init__(self):
        super().__init__(title="Retrieved Documents")
        self.docs: list[dict] = []

    def set(self, docs: list[dict]) -> None:
        self.docs = docs

    def get_info(self) -> str:
        if not self.docs:
            return "No relevant documents retrieved."
        return "\n\n".join(
            f"[{d['source']}] {d['content']}" for d in self.docs
        )

# Orchestration
rag.set(vector_db.search(query, k=4))
agent.run(query_input)
```

**Session**

```python
class SessionCtx(BaseDynamicContextProvider):
    def __init__(self):
        super().__init__(title="Session")
        self._data: dict[str, str] = {}

    def set(self, key: str, value: str) -> None:
        self._data[key] = value

    def get_info(self) -> str:
        if not self._data:
            return "No session state."
        return "\n".join(f"- {k}: {v}" for k, v in self._data.items())
```

**Cached database schema**

Providers are called on every run, so cache slow sources:

```python
import time

class DBSchemaCtx(BaseDynamicContextProvider):
    def __init__(self, conn, ttl_seconds: int = 300):
        super().__init__(title="Database Schema")
        self._conn = conn
        self._ttl = ttl_seconds
        self._cached: str = ""
        self._at: float = 0.0

    def get_info(self) -> str:
        now = time.time()
        if not self._cached or now - self._at > self._ttl:
            self._cached = render_schema(self._conn)
            self._at = now
        return self._cached
```

## Dynamic updates inside a run loop

Context providers are most powerful when mutated between calls. A research loop updates the `ScrapedContentContextProvider` after each scrape, then re-runs the agent with the new facts in prompt — see `atomic-examples/deep-research/deep_research/context_providers.py` and the main loop in `deep_research/main.py` for a working reference.

```python
ctx = ScrapedContentCtx()
agent.register_context_provider("scraped", ctx)

while not done:
    ctx.set(scrape(next_url))          # mutate provider state
    decision = agent.run(NextStep(...))  # provider renders fresh context
    done = decision.stop
```

The key property: register the provider once, mutate its fields between `agent.run()` calls, and the rendered prompt picks up the change automatically.

## Async data sources

`get_info()` is synchronous. When the data source is async, refresh before calling the agent:

```python
class AsyncCtx(BaseDynamicContextProvider):
    def __init__(self):
        super().__init__(title="Async Data")
        self._cached = ""

    async def refresh(self) -> None:
        self._cached = format(await fetch_remote())

    def get_info(self) -> str:
        return self._cached

await ctx.refresh()
await agent.run_async(input_data)
```

## Context that changes in a long conversation

<!-- shared: docs/guides/memory.md#Context That Changes in a Long Conversation -->
Model providers charge a lot less for the part of a request they've seen before, and that part ends at the first difference. Context providers stand in the system prompt, so in front of the whole conversation. With one that changes every turn (a clock, search results, the state of an order) you pay the full price for nearly all of it, every turn.

`context_placement="newest_message"` sends their text along with the newest message instead:

```python
agent = AtomicAgent[Input, Output](config=AgentConfig(
    client=client,
    model="gpt-5.6-terra",
    system_prompt_generator=system_prompt,
    context_placement="newest_message",
))
```

Your context providers stay the way they are. What changes:

- The system prompt and the earlier conversation are the same every turn, so OpenAI, Azure OpenAI, Claude and Gemini can read them from their cache.
- The model only sees the context of this moment. It never goes into the history.
- A small model can miss a change that stands far in front of the question, and answer from earlier in the chat or make something up. Beside the question it reads it better.
- The framework picks the exact spot, because the providers differ. At OpenAI and Azure OpenAI the context is a system message right behind the newest user message. Everywhere else it goes in front of the question, in the same message. On a Claude client the framework also sets the `cache_control` mark that turns Claude's caching on.

Leave it at `"system_prompt"`, the default, when the context hardly ever changes. OpenAI caches it there with the rest, and beside the newest message you pay the full price for it every turn. On Claude nothing is cached there until you turn its caching on yourself. Something big that never changes, like a database schema, belongs in `background`. Rules the model has to follow belong there too, since outside OpenAI the context becomes part of the user message.

Good to know:

- Caching starts at a minimum length (1,024 tokens at OpenAI, 4,096 at Gemini's newest models), so a short chat costs the same either way.
- Gemini promises nothing about its cache. Now and then a turn still pays the full price.
- Claude charges 25% extra for what it writes to its cache, and forgets it after 5 minutes without a message. When people usually take longer than that to answer, you pay more than without caching.
- Behind LiteLLM, OpenRouter or Instructor's Bedrock client the framework can't tell which model gets the request. The context goes in front of the question there, without a cache mark, and OpenAI's newest models and Claude then reuse little or nothing of the conversation.
- On a Claude client, set `tool_result_role="user"` when you use `add_tool_result()`. A tool result with the default role ends up in the system prompt, so the turn after each new one pays the full price.
- With `system_role=None` there's no system prompt, but the context still goes along with the question.
- A system prompt generator of your own is asked for its prompt without context providers, and for their text with `generate_context()`.
- With `Mode.MD_JSON` Instructor adds a line behind your question, and OpenAI's newest models then only reuse the system prompt. `Mode.TOOLS` and `Mode.JSON_SCHEMA` don't have that.
- The `completion:response` hook gives you the provider's own usage numbers, with how much came from the cache. [Tracing](https://eigenwise.github.io/atomic-agents/guides/observability.html) records it as `gen_ai.usage.cache_read.input_tokens`.

The rules of each provider: [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching), [Claude](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [Gemini](https://ai.google.dev/gemini-api/docs/caching).

---
<!-- /shared -->

## Common mistakes

- Slow I/O in `get_info()` — runs on every `agent.run()`.
- Returning a non-string from `get_info()` — it raises at prompt time, except `None`, which is left out without a word.
- Forgetting to register the provider after creating it — context silently missing.
- Duplicate titles across providers — they collide in the rendered prompt; use distinct titles.
- Storing secrets in the context — they end up in every LLM request. Inject only what the model needs to reason about.
