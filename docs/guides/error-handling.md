# Handle errors and retries

When the call to the model fails, `run()` raises Instructor's `InstructorRetryException`: for a rate limit, a wrong key,
a provider that's down and an answer that doesn't fit your output schema. The original error is its `__cause__`, so
`except openai.RateLimitError` around `run()` never matches.

## Catch a failed call

```python
import instructor
import openai
from instructor.core.exceptions import IncompleteOutputException, InstructorRetryException
from pydantic import ValidationError

from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema, BasicChatOutputSchema

client = instructor.from_openai(openai.OpenAI(), mode=instructor.Mode.JSON_SCHEMA)
agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
    config=AgentConfig(client=client, model="gpt-5.6-terra")
)
question = BasicChatInputSchema(chat_message="What is an atomic agent?")

try:
    print(agent.run(question).chat_message)
except InstructorRetryException as error:
    match error.__cause__:
        case openai.RateLimitError():
            print("Rate limited. Try again later.")
        case openai.AuthenticationError():
            print("The provider refused the API key.")
        case openai.APIConnectionError() | openai.InternalServerError():
            print("The provider is down or out of reach.")
        case ValidationError():
            print(f"No answer that fits the schema after {error.n_attempts} tries.")
        case _:
            raise
except IncompleteOutputException:
    print("The answer hit the token limit.")
```

`await agent.run_async(question)` raises the same. A failed call adds nothing to the history, so you can send the same
input again.

## What comes out of `run()`

| What happened | `__cause__` of `InstructorRetryException` | Requests sent by default |
|---|---|---|
| Rate limit (429) | `openai.RateLimitError` | 3 |
| Provider error (500 and up) | `openai.InternalServerError` | 3 |
| No connection, or a timeout | `openai.APIConnectionError` (`APITimeoutError` is one) | 3 |
| Wrong key (401) | `openai.AuthenticationError` | 1 |
| Refused request (400) | `openai.BadRequestError` | 1 |
| Answer doesn't fit the schema | `pydantic.ValidationError` | 4 |

An answer cut off at the token limit raises `IncompleteOutputException` instead, which has no cause.

With another provider, the cause is that SDK's own class, such as `anthropic.RateLimitError`. Anthropic's 529 is
`anthropic.OverloadedError`, which isn't an `InternalServerError`.

`str(error)` has the provider's message. After a bad answer it has every try with the model's raw completion, which
`error.failed_attempts` gives you as objects. Mind where you log that.

## Set the number of tries

There are two counters, both called `max_retries`:

- The provider SDK's (default 2) sends a request again after a rate limit, a 5xx, a timeout or a lost connection, and
  waits longer each time.
- Instructor's (default 3) sends the model its mistake and asks again when the answer doesn't fit.

```python
client = instructor.from_openai(openai.OpenAI(max_retries=5, timeout=30), mode=instructor.Mode.JSON_SCHEMA)
agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
    config=AgentConfig(client=client, model="gpt-5.6-terra", model_api_parameters={"max_retries": 1})
)
```

A rate limit that doesn't lift now takes 6 requests, and a bad answer gets one more try. `timeout` is per request, and
the OpenAI SDK's own is 600 seconds.

### With tenacity

For your own waits and rules, give Instructor a [tenacity](https://tenacity.readthedocs.io/) object instead of a number.
Tenacity comes with Instructor.

```python
import tenacity

policy = tenacity.Retrying(
    stop=tenacity.stop_after_attempt(3),
    wait=tenacity.wait_exponential(max=10),
    retry=tenacity.retry_if_exception_type(
        (openai.APIConnectionError, openai.InternalServerError, openai.RateLimitError, ValidationError)
    ),
    reraise=True,
)
client = instructor.from_openai(openai.OpenAI(max_retries=0), mode=instructor.Mode.JSON_SCHEMA)
agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
    config=AgentConfig(client=client, model="gpt-5.6-terra", model_api_parameters={"max_retries": policy})
)
```

- The tries multiply: each tenacity attempt gets the SDK's retries too. Three attempts on top of the SDK's two retries
  is 9 requests, hence `max_retries=0` on the SDK.
- Without `retry=`, tenacity repeats every error, a wrong key too.
- Without `reraise=True`, `__cause__` is a `tenacity.RetryError` and the original error is buried inside it.
- An async client needs `tenacity.AsyncRetrying`. Give every agent its own: calls that share one at the same time count
  each other's attempts.

## Streams

A stream can also fail halfway, so catch more around the loop:

```python
try:
    for partial in agent.run_stream(question):
        print(partial.chat_message)
except Exception as error:
    print(f"The stream failed with {type(error).__name__}. Drop what you've shown.")
```

A rate limit or a wrong key still arrives as `InstructorRetryException`. These can come out of `run_stream()` and
`run_async_stream()` without that wrapper:

- `pydantic.ValidationError` or `ValueError` for an answer that doesn't fit
- `httpx.ReadError` or `httpx.ReadTimeout` when the connection drops
- `openai.APIError` when the provider sends an error inside the stream

When the model refuses to answer, OpenAI's stream ends without an error and without a single part. If nothing came
through the loop, treat it as a refusal.

In a stream, Instructor can only ask again for a bad answer in `run_stream()`, before the first part arrives. A stream
cut off at the token limit doesn't raise for that: if the half answer passes your schema, it goes into the history.

To log every failed attempt, use [hooks](hooks.md). They can watch a call, but they can't retry it. For what a refused
request says and which mode to use, see [Models and modes](models-and-modes.md).
