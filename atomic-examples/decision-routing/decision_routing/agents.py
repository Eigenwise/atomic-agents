"""The agents that write: one per team, and one that asks the customer what they mean."""

import instructor

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BasicChatOutputSchema
from atomic_agents.context import SystemPromptGenerator
from pydantic import Field

MODEL = "gpt-5.6-terra"


class TeamInput(BaseIOSchema):
    """A message that was routed to this team."""

    chat_message: str = Field(..., description="What the customer wrote")
    account_notes: str = Field(..., description="What we know about their account")
    is_urgent: bool = Field(..., description="Whether the customer is blocked until this is solved")


SupportAgent = AtomicAgent[TeamInput, BasicChatOutputSchema]


def build_agents(client: instructor.Instructor) -> dict[str, SupportAgent]:
    return {
        "billing": _build_agent(client, "You answer questions about invoices, payments and refunds."),
        "technical": _build_agent(client, "You solve errors, setup problems and integration problems."),
        "ask_the_customer": _build_agent(
            client, "It is unclear whether this is about billing or something technical. Ask one short question to find out."
        ),
    }


def _build_agent(client: instructor.Instructor, background: str) -> SupportAgent:
    prompt = SystemPromptGenerator(
        background=[background],
        output_instructions=["At most three sentences.", "When it is urgent, start with what they can do right now."],
    )
    return SupportAgent(
        AgentConfig(
            client=client,
            model=MODEL,
            system_prompt_generator=prompt,
            # OpenAI refuses tools in Chat Completions on this model with any other value, the default included.
            model_api_parameters={"reasoning_effort": "none"},
        )
    )
