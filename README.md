<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./.assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./.assets/logo-light.svg">
    <img src="https://raw.githubusercontent.com/Eigenwise/atomic-agents/main/.assets/logo.png" alt="Atomic Agents" width="380"/>
  </picture>
</p>

# Write agents like you write code

In Atomic Agents, an agent is a normal piece of Python: one thing in, one thing out. You snap the pieces together, and your own code decides what comes next.

<img src="https://raw.githubusercontent.com/eigenwise/atomic-agents/main/.assets/readme-your-code-decides.svg" alt="AI reads and writes, your code decides. The agent read_order turns an Email into an Order. An if statement in your own code looks at the quantity and picks check_shelf or check_supplier. Both give a Stock, and the agent write_reply turns that into a Reply." width="440"/>

That's a shop that answers its email. This is the first piece. It needs a [key from OpenAI](https://platform.openai.com/api-keys), or [another provider](#another-model-provider):

```bash
pip install "atomic-agents>=2"    # Python 3.12 or newer
export OPENAI_API_KEY="sk-..."    # PowerShell: $env:OPENAI_API_KEY = "sk-..."
```

```python
from typing import Literal

import instructor
from openai import OpenAI
from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema

class Email(BaseIOSchema):
    """An email from a customer."""
    text: str

class Order(BaseIOSchema):
    """What the customer wants to buy."""
    product: Literal["blue mug", "red mug", "teapot"]
    quantity: int
    rush: bool

client = instructor.from_openai(OpenAI())
read_order = AtomicAgent[Email, Order](AgentConfig(client=client, model="gpt-6-luna"))

email = Email(text="Hi! Can we get 40 blue mugs? We need them this week, it's urgent.")
order = read_order.run(email)
print(order)
```

```text
{"product":"blue mug","quantity":40,"rush":true}
```

`order` is a normal Python object. Your editor knows its fields, and you can test the code around it.

[Documentation](https://eigenwise.github.io/atomic-agents/) · [Examples](https://eigenwise.github.io/atomic-agents/examples/index.html) · [Discord](https://discord.gg/J3W9b5AZJR) · [Reddit](https://www.reddit.com/r/AtomicAgents/) · [PyPI](https://pypi.org/project/atomic-agents/)

## Snap the pieces together

Not every piece needs AI. A tool is plain Python with the same kind of input and output as an agent. Here are two, the agent that writes the reply, and the `if` from the picture:

```python
from atomic_agents import BaseTool

class Stock(BaseIOSchema):
    """What was ordered and how much of it we can send."""
    product: str
    ordered: int
    can_send: int

class Reply(BaseIOSchema):
    """One friendly sentence that says what we can send and, when we know it, on which day."""
    text: str

SHELF = {"blue mug": 25, "red mug": 60, "teapot": 8}
SUPPLIER = {"blue mug": 500, "red mug": 300, "teapot": 90}

class CheckShelf(BaseTool[Order, Stock]):
    """Looks up how many are on our own shelf."""

    def run(self, params: Order) -> Stock:
        can_send = min(params.quantity, SHELF[params.product])
        return Stock(product=params.product, ordered=params.quantity, can_send=can_send)

class CheckSupplier(BaseTool[Order, Stock]):
    """Looks up how many the supplier has. For real, you'd call their API here."""

    def run(self, params: Order) -> Stock:
        can_send = min(params.quantity, SUPPLIER[params.product])
        return Stock(product=params.product, ordered=params.quantity, can_send=can_send)

check_shelf = CheckShelf()
check_supplier = CheckSupplier()
write_reply = AtomicAgent[Stock, Reply](AgentConfig(client=client, model="gpt-6-luna"))

if order.quantity > 25:
    stock = check_supplier.run(order)
else:
    stock = check_shelf.run(order)

print(write_reply.run(stock).text)
```

```text
We can send all 40 blue mugs.
```

Two pieces fit when one gives what the other takes. Both tools take an `Order` and give a `Stock`, so `write_reply` never notices which one ran.

A tool fits in the place of an agent too. Is one fixed sentence good enough for the reply? Then swap `write_reply` for a tool that takes a `Stock` and gives a `Reply`:

<img src="https://raw.githubusercontent.com/eigenwise/atomic-agents/main/.assets/readme-swap-a-piece.svg" alt="Swap one piece, the rest stays the same. The same chain twice: Email, read_order, Order, check_shelf, Stock, write_reply, Reply. In the second one fill_template, plain Python, stands in the place of the agent write_reply." width="440"/>

You call each step yourself, so you can print, test or stop at whatever came out before you go on.

## What the model gets to see

`write_reply` doesn't know yet when the mugs go out. A context provider tells it. Its `get_info()` runs again for every call, so it can read a database, a file or the clock. And `show` prints the messages to the model, right before they're sent:

```python
from atomic_agents.context import BaseDynamicContextProvider, SystemPromptGenerator

class Deliveries(BaseDynamicContextProvider):
    def get_info(self) -> str:
        return "The next delivery leaves on Thursday."

prompt = SystemPromptGenerator(
    background=["You answer customers of a small pottery shop."],
    context_providers={"deliveries": Deliveries(title="Deliveries")},
)
write_reply = AtomicAgent[Stock, Reply](
    AgentConfig(client=client, model="gpt-6-luna", system_prompt_generator=prompt)
)

def show(**request):
    for message in request["messages"]:
        print(f"[{message['role']}]\n{message['content']}\n")

client.on("completion:kwargs", show)
print(write_reply.run(stock).text)
```

```text
[system]
# IDENTITY and PURPOSE
- You answer customers of a small pottery shop.

# OUTPUT INSTRUCTIONS
- Always respond using the proper JSON schema.
- Always use the available additional information and context to enhance the response.

# EXTRA INFORMATION AND CONTEXT
## Deliveries
The next delivery leaves on Thursday.

[user]
{"product":"blue mug","ordered":40,"can_send":40}

We can send all 40 blue mugs, and the next delivery leaves on Thursday.
```

One more thing goes along that `show` leaves out: `Reply` as a JSON schema, so the model knows what to fill in. When the answer doesn't fit that schema, the model gets the error back and tries again, three more times at most. After that you get an `InstructorRetryException`.

An agent holds one conversation: on the next run, it sends this message and its answer along too. So give every customer their own agent, or call `write_reply.reset_history()` before the next one.

## Where to go next

| You want to | Start here |
| --- | --- |
| Build your first agent, with a conversation and streaming | [Quickstart](https://eigenwise.github.io/atomic-agents/guides/quickstart.html) |
| See a whole program | [Examples](https://eigenwise.github.io/atomic-agents/examples/index.html): a chatbot over your documents, deep research, web search, a support desk, MCP and more |
| Connect several agents | [Orchestration](https://eigenwise.github.io/atomic-agents/guides/orchestration.html) |
| See what an agent did, in Grafana, Langfuse, Phoenix or any OpenTelemetry tool | [Observability](https://eigenwise.github.io/atomic-agents/guides/observability.html) |

## Ready-made tools

The [Atomic Forge](https://github.com/eigenwise/atomic-agents/tree/main/atomic-forge) has tools for web search, PDFs, the weather, YouTube, image and video generation and more. You pick one, its code is copied into your project, and from then on it's yours to change. Run `atomic` for a menu, or copy a folder from [atomic-forge/tools](https://github.com/eigenwise/atomic-agents/tree/main/atomic-forge/tools).

## Another model provider

Atomic Agents talks to models through [Instructor](https://github.com/567-labs/instructor), which gets the model to fill in your class. The agents and tools that fit together, history, context providers, MCP and tracing come on top. With Instructor alone, you write those yourself.

So Anthropic, Gemini, Groq, Mistral, Ollama and everything that speaks the OpenAI API work too. Install the provider and change the client:

```bash
pip install "instructor[anthropic]"    # or [groq], [google-genai], ...
```

The [quickstart](https://eigenwise.github.io/atomic-agents/guides/quickstart.html) has a client for each.

## Working with a coding assistant

Give your assistant the framework's skills, so it knows how Atomic Agents works today. In Claude Code:

```
/plugin marketplace add eigenwise/atomic-agents
/plugin install atomic-agents@eigenwise
```

In Cursor, Copilot, Codex, Windsurf and others:

```bash
npx skills add eigenwise/atomic-agents
```

All docs in one file: [llms-full.txt](https://eigenwise.github.io/atomic-agents/llms-full.txt).

## Help out

Found a bug or want to add something? The [contributing guide](https://eigenwise.github.io/atomic-agents/contributing.html) tells you how to set up the project.

Atomic Agents is free, under the [MIT license](https://github.com/eigenwise/atomic-agents/blob/main/LICENSE). If it saves you time, [a sponsorship on GitHub](https://github.com/sponsors/Eigenwise) or [a coffee](https://ko-fi.com/eigenwise) helps me keep working on it.
