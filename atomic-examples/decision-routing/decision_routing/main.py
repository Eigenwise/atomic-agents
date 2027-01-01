"""Route support messages with a decision model, then let an agent write the answer."""

import os
import sys

import instructor
from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from atomic_agents import AtomicDecision, DecisionResult

from decision_routing.agents import MODEL, SupportAgent, TeamInput, build_agents
from decision_routing.triage import FRUSTRATION_LEVELS, URGENT, SupportMessage, Triage, build_triage, choose_next_step

BAR_WIDTH = 20
MESSAGES = [
    SupportMessage(
        chat_message="I was charged twice this month. Can I get one of them back?",
        account_notes="Two payments of 49 euro on 1 December. No open tickets.",
    ),
    SupportMessage(
        chat_message="Every export fails with error 500 and I have to send my report today.",
        account_notes="Pro plan, paid. Exports had an incident this morning.",
    ),
    SupportMessage(
        chat_message="My account stopped working after I changed my card.",
        account_notes="Card changed yesterday. No failed payments, no incidents.",
    ),
    SupportMessage(
        chat_message="Third time I'm writing. Nobody answers, and you keep taking my money!",
        account_notes="Two unanswered tickets about a cancelled plan.",
    ),
]

console = Console()


def main() -> None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit(
            "OPENAI_API_KEY is not set. The agents that write the answers need it, so add it to your environment or .env."
        )
    decision_model = "typesafe/jev-1.14.0" if os.getenv("TYPESAFE_API_KEY") else "openai/gpt-6-luna"
    triage = build_triage(decision_model)
    agents = build_agents(instructor.from_provider(f"openai/{MODEL}", mode=instructor.Mode.JSON_SCHEMA))
    for message in MESSAGES:
        handle(message, triage, agents)


def handle(message: SupportMessage, triage: AtomicDecision[SupportMessage, Triage], agents: dict[str, SupportAgent]) -> None:
    console.rule(escape(message.chat_message))
    result = triage.run_with_probabilities(message)
    show_numbers(result)
    next_step = choose_next_step(result)
    if next_step == "hand_to_a_person":
        console.print("[bold red]To a person:[/] the customer is clearly angry, no agent answers this one.")
        return
    writer = result.output.team if next_step == "let_the_team_answer" else next_step
    # An agent remembers its earlier runs, and those were other customers.
    agents[writer].reset_history()
    answer = agents[writer].run(TeamInput(**message.model_dump(), is_urgent=result.output.is_urgent > URGENT))
    console.print(f"[bold green]{writer}:[/] {escape(answer.chat_message)}")


def show_numbers(result: DecisionResult[Triage]) -> None:
    # A redirected Windows console cannot encode the block character.
    bar = "#" if console.options.ascii_only else "█"
    table = Table("question", "answer", "probability", "")
    for question, answer in result.answers.items():
        table.add_section()
        table.add_row(question, "", "", "" if answer.confidence is None else f"confidence {answer.confidence:.2f}")
        for option, probability in answer.probabilities.items():
            label = FRUSTRATION_LEVELS[int(option)] if question == "frustration" else option
            table.add_row("", label, f"{probability:.2f}", bar * round(probability * BAR_WIDTH))
    console.print(table)


if __name__ == "__main__":
    main()
