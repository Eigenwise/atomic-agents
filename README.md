<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./.assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./.assets/logo-light.svg">
    <img src="https://raw.githubusercontent.com/Eigenwise/atomic-agents/main/.assets/logo.png" alt="Atomic Agents" width="380"/>
  </picture>
</p>

# Write agents like you write code

Atomic Agents is a Python framework. Each agent takes one typed object and gives you another. What happens between the steps is your own code.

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

email = Email(text="Hi! Can we get 40 blue mugs? We need them tomorrow, it's urgent.")
order = read_order.run(email)
print(order)

if order.quantity > 25:
    print("Big order, let sales know")
```

```text
{"product":"blue mug","quantity":40,"rush":true}
Big order, let sales know
```

`order` is a normal Python object. Your editor knows its fields, you can test the code around it, and the `if` is yours.

<img src="https://raw.githubusercontent.com/eigenwise/atomic-agents/main/.assets/readme-one-agent.svg" alt="An Email goes into the agent read_order. It asks the model and checks that it got an Order. The Order comes out with a product, a quantity and rush, and your own code decides what happens next." width="520"/>

[Documentation](https://eigenwise.github.io/atomic-agents/) · [Examples](https://eigenwise.github.io/atomic-agents/examples/index.html) · [Discord](https://discord.gg/J3W9b5AZJR) · [Reddit](https://www.reddit.com/r/AtomicAgents/) · [PyPI](https://pypi.org/project/atomic-agents/)

## Snap the pieces together

Two pieces fit when one gives what the other takes. `read_order` gives an `Order`, so anything that takes an `Order` can come next: another agent, or a tool. A tool is plain Python with the same kind of input and output.

<img src="https://raw.githubusercontent.com/eigenwise/atomic-agents/main/.assets/readme-chain.svg" alt="An Email goes into the agent read_order, which gives an Order. The tool check_stock takes that Order and gives a Stock. The agent write_reply takes that Stock and gives a Reply. Another tool that takes an Order and gives a Stock fits in the same place as check_stock." width="520"/>

```python
from atomic_agents import BaseTool

class Stock(BaseIOSchema):
    """What was ordered and what is on the shelf."""
    product: str
    ordered: int
    on_shelf: int

class Reply(BaseIOSchema):
    """One friendly sentence that tells the customer what we can send today."""
    text: str

SHELF = {"blue mug": 25, "red mug": 60, "teapot": 8}

class CheckStock(BaseTool[Order, Stock]):
    """Looks up how many are on the shelf."""

    def run(self, params: Order) -> Stock:
        on_shelf = SHELF[params.product]
        return Stock(product=params.product, ordered=params.quantity, on_shelf=on_shelf)

check_stock = CheckStock()
write_reply = AtomicAgent[Stock, Reply](AgentConfig(client=client, model="gpt-6-luna"))

stock = check_stock.run(order)
print(write_reply.run(stock).text)
```

```text
We can send 25 blue mugs today; the remaining 15 from your order are not currently on the shelf.
```

You call each step yourself, so you can look at what came out before you go on. Want to ask your supplier instead of the shelf? Write a tool that takes an `Order` and gives a `Stock`, and put it in the same place. The rest stays as it is.

## What the model gets to see

An agent sends the model five things. You set each of them in code, so you always know what's in there.

<img src="https://raw.githubusercontent.com/eigenwise/atomic-agents/main/.assets/readme-what-the-model-sees.svg" alt="A Stock goes into the agent write_reply. It sends the model your instructions, what is true right now, its earlier runs, the Stock and the shape of a Reply. When the answer doesn't fit Reply, the model tries again with the error. When it fits, the Reply comes out." width="520"/>

`write_reply` doesn't know yet that more mugs are on the way. A context provider tells it. Its `get_info()` runs again for every call, so it can read a database, a file or the clock:

```python
from atomic_agents.context import BaseDynamicContextProvider, SystemPromptGenerator

class Deliveries(BaseDynamicContextProvider):
    def get_info(self) -> str:
        return "25 blue mugs arrive on Thursday."

prompt = SystemPromptGenerator(
    background=["You answer customers of a small pottery shop."],
    context_providers={"deliveries": Deliveries(title="Deliveries on the way")},
)
write_reply = AtomicAgent[Stock, Reply](
    AgentConfig(client=client, model="gpt-6-luna", system_prompt_generator=prompt)
)

print(write_reply.run(stock).text)
```

```text
We can send 25 blue mugs today, and the remaining 15 are expected to arrive Thursday.
```

An agent remembers its earlier runs. For a chatbot that's what you want. For one email after the other, call `write_reply.reset_history()` in between.

## Where to go next

| You want to | Start here |
| --- | --- |
| Build your first agent, with a conversation and streaming | [Quickstart](https://eigenwise.github.io/atomic-agents/guides/quickstart.html) |
| See a whole program | [Examples](https://eigenwise.github.io/atomic-agents/examples/index.html): a chatbot over your documents, deep research, web search, a support desk, MCP and more |
| Connect several agents | [Orchestration](https://eigenwise.github.io/atomic-agents/guides/orchestration.html) |
| See what an agent did, in Grafana, Langfuse, Phoenix or any OpenTelemetry tool | [Observability](https://eigenwise.github.io/atomic-agents/guides/observability.html) |

## Ready-made tools

The [Atomic Forge](https://github.com/eigenwise/atomic-agents/tree/main/atomic-forge) has tools for web search, PDFs, the weather, YouTube and more. You pick one, its code is copied into your project, and from then on it's yours to change. Run `atomic` for a menu, or copy a folder from [atomic-forge/tools](https://github.com/eigenwise/atomic-agents/tree/main/atomic-forge/tools).

## Another model provider

Atomic Agents talks to models through [Instructor](https://github.com/567-labs/instructor), so Anthropic, Gemini, Groq, Mistral, Ollama and everything that speaks the OpenAI API work too. Install the provider and change the client:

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
