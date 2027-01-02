# Schema Diagram Example

Atomic Agents has no graph or pipeline object: the flow of an application is the Python code you write. What the framework does know is the input and output schema of every agent and tool. This example draws those as a [Mermaid](https://mermaid.js.org/) flowchart, plus the links between components that you declare.

## Getting Started

1. Clone the Atomic Agents repository:
   ```bash
   git clone https://github.com/eigenwise/atomic-agents
   ```

2. Navigate to the schema-diagram directory:
   ```bash
   cd atomic-agents/atomic-examples/schema-diagram
   ```

3. Install dependencies using uv:
   ```bash
   uv sync
   ```

4. Run the example:
   ```bash
   uv run python schema_diagram/main.py
   ```

No API key is needed. Drawing reads the schemas and never calls a model.

## The support desk

`pipeline.py` has a small support desk: the `triage` agent reads a customer's message and picks words to look up, the `article lookup` tool finds help articles with them, and the `reply` agent answers with those articles. `main.py` prints this, which GitHub, GitLab and the Mermaid Live Editor show as a diagram:

```mermaid
flowchart LR
    s_CustomerMessage["<b>CustomerMessage</b><br>text: str"]
    s_Triage["<b>Triage</b><br>topic: Literal['billing', 'technical', 'other']<br>search_terms: list[str]"]
    s_ArticleQuery["<b>ArticleQuery</b><br>search_terms: list[str]<br>limit: int = 3"]
    s_Articles["<b>Articles</b><br>articles: list[Article]"]
    s_ReplyInput["<b>ReplyInput</b><br>text: str<br>articles: list[Article]"]
    s_Reply["<b>Reply</b><br>text: str<br>cited_titles: list[str] = list()"]
    s_Article["<b>Article</b><br>title: str<br>body: str"]
    c_triage(["<b>triage</b><br><i>AtomicAgent</i>"])
    c_article_lookup[["<b>article lookup</b><br><i>ArticleLookup</i>"]]
    c_reply(["<b>reply</b><br><i>AtomicAgent</i>"])
    s_CustomerMessage --> c_triage --> s_Triage
    s_ArticleQuery --> c_article_lookup --> s_Articles
    s_ReplyInput --> c_reply --> s_Reply
    s_Articles ---|"articles"| s_Article
    s_ReplyInput ---|"articles"| s_Article
    s_Triage -.->|"search_terms"| s_ArticleQuery
    s_Articles -.->|"articles"| s_ReplyInput
```

- Each rectangle is a schema with its fields, written as Python types. A field with a default shows it.
- Pill shapes are agents and decisions, boxes with double edges are tools, and rounded rectangles are `Step`s.
- A solid arrow goes from a component's input schema to the component and on to its output schema. When two components use the same schema class, it is drawn once and the arrows meet there.
- A dotted arrow is a `Link`: code that builds one component's input from another's output. Without a label of its own it shows the fields the two schemas have in common.
- A line without an arrow joins a schema to a model used in one of its fields, such as `Article` in `list[Article]`.

## Draw your own

```python
from schema_diagram.diagram import Link, Step, draw

print(
    draw(
        {"planner": planner_agent, "search": search_tool, "dedupe": Step(SearchResults, SearchResults)},
        [Link("planner", "search", "sub_topics[].initial_queries -> queries"), Link("search", "dedupe")],
        direction="TB",
    )
)
```

- The keys are the names in the diagram. A value can be an `AtomicAgent`, an `AtomicDecision`, a `BaseTool` (the tools `fetch_mcp_tools` makes included) or a `Step` for plain code, with the schemas it takes and returns.
- `direction` is `LR` (the default), `RL`, `TB`, `TD` or `BT`.
- `nested=False` leaves out the models used inside fields.

Names, labels and types are escaped, so quotes, `<`, `>` and `#` show as they are.

## What it does not show

Only what the schemas and your links say. Loops, conditions and values that skip a step, such as the customer's `text` that reaches `reply` from the original message, live in your code and don't show up.
