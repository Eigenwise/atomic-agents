# Decisions

A decision model picks from the answers you give it and says how likely each one is. `AtomicDecision` puts that behind the same kind of schemas an agent uses: you give it an input schema and a decision schema, and `run()` hands you the decision schema filled in.

## Decision or agent?

Use a decision when you can list the possible answers up front: which team handles a ticket, whether a message is urgent, how angry a customer sounds on a scale you describe. You get probabilities to set limits on.

Use an `AtomicAgent` when you need the model to write something: a reply, a summary, a search query, or parameters you can't list in advance. A decision can't produce free text, and it has no chat history, system prompt, context providers or hooks.

## A first decision

Decisions run on an Instructor client in decisions mode, which works with OpenAI, TypeSafe and, for TypeSafe's models, OpenRouter. The model name lives on that client, so `DecisionConfig` has no `model`.

```python
from typing import Annotated, Literal

import instructor
from instructor.decisions import Choice, Noul, Score
from pydantic import Field

from atomic_agents import AtomicDecision, BaseIOSchema, DecisionConfig


class SupportMessage(BaseIOSchema):
    """A customer's message."""

    chat_message: str = Field(..., description="What the customer wrote")


class Triage(BaseIOSchema):
    """Where a support message goes."""

    team: (
        Annotated[Literal["billing"], Choice("Invoices, payments and refunds")]
        | Annotated[Literal["technical"], Choice("Errors, setup and integrations")]
    ) = Field(..., description="Which team should answer this message?")
    is_urgent: Annotated[float, Noul("Is the customer unable to work until this is solved?")]
    frustration: Annotated[float, Score("How frustrated is the customer?", levels=["Calm", "Annoyed", "Angry"])]


# Reads OPENAI_API_KEY. For TypeSafe use "typesafe/jev-1.14.0", which reads TYPESAFE_API_KEY.
client = instructor.from_provider("openai/gpt-6-luna", mode=instructor.Mode.DECISIONS)
triage = AtomicDecision[SupportMessage, Triage](DecisionConfig(client=client, name="support triage"))

decision = triage.run(SupportMessage(chat_message="I was charged twice this month."))
print(decision.team, decision.is_urgent, decision.frustration)
```

If you already have an OpenAI SDK client, wrap it with `instructor.from_openai(openai.OpenAI(), mode=instructor.Mode.DECISIONS)`.

A named subclass works too: `class Router(AtomicDecision[SupportMessage, Triage])`, then `Router(config)`.

## The three kinds of field

The markers come from `instructor.decisions`.

| Marker | Field type | What you get back |
|---|---|---|
| `Choice` | `Literal`, or a union of annotated literals | The picked value |
| `Noul` | `float` | The probability that the answer is yes, from 0 to 1 |
| `Score` | `float` | A position on your levels, from 0 (the first) to the last level's number. It can fall between two levels |

An enum works as a choice too, without the `Choice` marker on the field. To describe its options, make it a `Choices`:

```python
from instructor.decisions import Choices


class Team(Choices):
    """The teams that answer support messages."""

    BILLING = Choice("Invoices, payments and refunds")
    TECHNICAL = Choice("Errors, setup and integrations")


class TeamTriage(BaseIOSchema):
    """Which team a support message goes to."""

    team: Team = Field(..., description="Which team should answer this message?")
```

A free text field (`str`) and a plain `bool` are refused when you run the decision. Ask a yes or no as a `Noul` and set your own limit on the number.

## What the model sees

The model gets:

- the values of your input
- the question of each field
- the descriptions of the options and score levels

It does **not** get the docstrings of your schemas or the field descriptions of your input schema. Anything the model needs to know goes into a question, an option description or an input value.

Where the question comes from depends on the kind of field. For a choice it's the field's `description`. For `Noul` and `Score` it's the first argument of the marker. One exception: an enum field without a description of its own sends the enum's docstring as the question.

## The numbers

`run_with_probabilities()` returns a `DecisionResult`:

```python
result = triage.run_with_probabilities(SupportMessage(chat_message="I was charged twice this month."))

result.output  # the Triage you'd get from run()
result.answers["team"].probabilities  # {"billing": 0.91, "technical": 0.09}
result.answers["team"].confidence  # the vendor's confidence in this answer
result.answers["is_urgent"].probabilities  # {"true": 0.25, "false": 0.75}
result.answers["is_urgent"].confidence  # None
result.raw  # the reply as the vendor sent it
```

The keys are strings. Score levels are `"0"`, `"1"` and so on, and a yes or no has `"true"` and `"false"`.

A **probability** says how likely one answer is. A **confidence** is one number for how clear the whole answer is, and the two are on different scales. On TypeSafe, the confidence of a choice says how far the top probability is above an even split: 0.60 on top is a confidence of 0.20 with two options and 0.50 with five. OpenAI sends a confidence without saying how it computes it.

So:

- For a choice, put your limit on the probability of the pick: `result.answers["team"].probabilities[result.output.team] < 0.75`. With an enum the pick is a member, so use `result.output.team.value`.
- For a score, the confidence helps you see whether the score is clear. A score in the middle can mean "clearly the middle level" or "split between both ends".
- A yes or no has no confidence. The probability is all there is.

A limit you tuned on one model won't carry over to another, so check it again when you switch.

If a reply carries no probabilities or confidence for a choice or a score, `run()` still returns the pick and `run_with_probabilities()` raises a `ValueError` that names the field.

## Refusals and errors

A refused question or a missing answer raises a `ValueError`, so you never get a half-filled decision:

```python
message = SupportMessage(chat_message="I was charged twice this month.")

try:
    decision = triage.run(message)
except ValueError as error:
    print(f"No decision, sending it to a person: {error}")
```

A schema mistake, like a `str` field or a choice without a question, raises a `ValueError` too. Run a new schema once before you catch it.

HTTP errors come through as the client raises them: `httpx.HTTPStatusError` with `from_provider`, `openai.APIStatusError` with a wrapped OpenAI client.

**Nothing is retried.** If you want retries, wrap the call yourself.

## Async

Build an async client and use the `_async` methods:

```python
import asyncio

client = instructor.from_provider("openai/gpt-6-luna", async_client=True, mode=instructor.Mode.DECISIONS)
triage = AtomicDecision[SupportMessage, Triage](DecisionConfig(client=client))


async def main() -> None:
    message = SupportMessage(chat_message="I was charged twice this month.")
    decision = await triage.run_async(message)
    result = await triage.run_with_probabilities_async(message)
    print(decision.team, result.answers["team"].probabilities)


asyncio.run(main())
```

A sync client only works with `run` and `run_with_probabilities`, an async client only with the `_async` ones.

## Turning an agent router into a decision

A router agent usually looks like this:

```python
import openai

from atomic_agents import AgentConfig, AtomicAgent


class Route(BaseIOSchema):
    """Which agent should handle the message."""

    agent: Literal["billing", "technical"] = Field(..., description="The agent that should answer")


client = instructor.from_openai(openai.OpenAI(), mode=instructor.Mode.JSON_SCHEMA)
router = AtomicAgent[SupportMessage, Route](AgentConfig(client=client, model="gpt-6-luna"))
```

To make it a decision:

1. Move what the system prompt says about each route into the description of its option, and the routing question into the field's description.
2. Put anything else the model needs into the input schema as a value, since there's no system prompt or context provider.
3. Swap the client for one in decisions mode and `AtomicAgent` for `AtomicDecision`.

```python
class Route(BaseIOSchema):
    """Which agent should handle the message."""

    agent: (
        Annotated[Literal["billing"], Choice("Invoices, payments and refunds")]
        | Annotated[Literal["technical"], Choice("Errors, setup and integrations")]
    ) = Field(..., description="Which agent should answer this message?")


client = instructor.from_provider("openai/gpt-6-luna", mode=instructor.Mode.DECISIONS)
router = AtomicDecision[SupportMessage, Route](DecisionConfig(client=client))
```

`router.run(message).agent` gives you the same value as before, and `run_with_probabilities` lets you ask the customer what they mean when the router is unsure.

**See also**: [Orchestration](orchestration.md) and the [API reference](/api/agents).
