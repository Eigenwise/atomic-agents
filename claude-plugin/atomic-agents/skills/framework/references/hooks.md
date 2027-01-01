# Hooks

## Contents
- The events
- Registration and management
- Telemetry pattern
- Validation-error inspection
- Errors and retries
- Production logging
- Common mistakes

Atomic Agents surfaces Instructor's hook system on every agent. Use hooks for telemetry, validation-error inspection and logging. A hook only watches: `run()` still raises, so catch the failure around it.

Full working example in the repo: `atomic-examples/hooks-example/hooks_example/main.py`.

## The events

<!-- shared: docs/guides/hooks.md#Supported Hook Events -->
| Event | Fires | The handler receives |
|-------|-------|----------------------|
| `completion:kwargs` | Before each request | The request as keyword arguments (`messages`, `model`, `tools`, `tool_choice`), so take `**kwargs` |
| `completion:response` | After each answer, also one that then fails validation | The raw completion |
| `completion:usage` | After an answer that reports token usage | The usage object |
| `parse:error` | Each time an answer fails validation | The `ValidationError` |
| `completion:error` | When the call to the provider fails | The exception |
| `completion:last_attempt` | When the last attempt fails, before `run()` raises | The exception |
| `token:counted` | Each time `get_context_token_count()` runs | The `TokenCountResult` |

`parse:error`, `completion:error` and `completion:last_attempt` also pass `attempt_number`, `max_attempts` and
`is_last_attempt` as keyword arguments, and `completion:usage` passes `attempt_number`. A handler that doesn't take
them is called without them.
<!-- /shared -->

## Registration and management

```python
def on_response(response): ...
def on_error(error):    ...

agent.register_hook("completion:response", on_response)
agent.register_hook("completion:error",    on_error)

# Remove one handler
agent.unregister_hook("completion:error", on_error)

# Clear all handlers for an event
agent.clear_hooks("completion:error")

# Clear every registered handler
agent.clear_hooks()

# Toggle without unregistering
agent.disable_hooks()
agent.run(input_data)          # hooks skipped
agent.enable_hooks()

agent.hooks_enabled            # bool property, not a method
```

Keep handlers cheap. They run synchronously in the request path — a slow logger delays every `run()`.

## Telemetry pattern

```python
import time

metrics = {"attempts": 0, "errors": 0, "parse_errors": 0, "total_ms": 0.0}
_t0: float | None = None

def on_kwargs(**_):
    global _t0
    _t0 = time.perf_counter()
    metrics["attempts"] += 1

def on_response(_resp, **_):
    metrics["total_ms"] += (time.perf_counter() - _t0) * 1000

def on_parse_error(_err, **_):
    metrics["parse_errors"] += 1

def on_error(_err, **_):
    metrics["errors"] += 1

agent.register_hook("completion:kwargs",   on_kwargs)
agent.register_hook("completion:response", on_response)
agent.register_hook("parse:error",         on_parse_error)
agent.register_hook("completion:error",    on_error)
```

## Validation-error inspection

```python
from pydantic import ValidationError

def on_parse_error(error):
    if isinstance(error, ValidationError):
        for err in error.errors():
            loc  = ".".join(map(str, err["loc"]))
            kind = err["type"]
            msg  = err["msg"]
            logger.warning("LLM produced invalid field %s (%s): %s", loc, kind, msg)
```

Pydantic's `err["type"]` (`"missing"`, `"string_too_short"`, `"literal_error"`, …) identifies what the model got wrong. Use it to sharpen field `description=` text or tighten `Literal` sets.

## Errors and retries

A hook can't retry a call or keep its error from your code, so don't build a retry loop on hooks. The provider SDK already sends a request again after a rate limit, a 5xx or a timeout, and Instructor asks again when the answer doesn't fit the schema. What still fails comes out of `run()` as `InstructorRetryException`, with the original error as its `__cause__`. [Handle errors and retries](https://eigenwise.github.io/atomic-agents/guides/error-handling.html) shows how to catch it and set the number of tries.

## Production logging

One handler per concern; register them at agent construction time.

```python
import logging, uuid
log = logging.getLogger("agent")

class RequestLogger:
    def __init__(self):
        self.request_id: str = ""

    def on_kwargs(self, **kwargs):
        self.request_id = str(uuid.uuid4())
        log.info("agent.call", extra={"request_id": self.request_id, "model": kwargs.get("model")})

    def on_response(self, _resp):
        log.info("agent.ok", extra={"request_id": self.request_id})

    def on_error(self, error):
        log.error("agent.error", extra={"request_id": self.request_id, "error": str(error)})

rl = RequestLogger()
agent.register_hook("completion:kwargs",   rl.on_kwargs)
agent.register_hook("completion:response", rl.on_response)
agent.register_hook("completion:error",    rl.on_error)
```

Don't log full request/response payloads — they can contain user PII and inflate log volume. Log the `request_id` + model + timing and correlate with upstream logs.

## Common mistakes

- Raising from a hook to stop a call. Instructor catches it and only warns, so `run()` carries on.
- Doing slow I/O in a hook — blocks every `run()`. Push to a queue if the work is heavy.
- Reading `parse:error` as a failed `run()` — a retry may still succeed. `completion:last_attempt` is the final failure.
- Using `agent.hooks_enabled()` — it is a read-only **property**, not a method. Drop the parentheses.
- Registering the same handler twice — duplicates run twice. `unregister_hook` the old one first.
