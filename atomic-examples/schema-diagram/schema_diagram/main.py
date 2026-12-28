"""Print the Mermaid diagram of the support desk in pipeline.py."""

import instructor
import openai

from schema_diagram.diagram import Link, draw
from schema_diagram.pipeline import build_components

LINKS = [
    Link("triage", "article lookup"),
    Link("article lookup", "reply"),
]


def support_desk_diagram() -> str:
    # Drawing reads the schemas and never calls the model, so the client needs no real key.
    client = instructor.from_openai(openai.OpenAI(api_key="not-used-for-drawing"))
    return draw(build_components(client), LINKS)


if __name__ == "__main__":
    print("```mermaid")
    print(support_desk_diagram(), end="")
    print("```")
