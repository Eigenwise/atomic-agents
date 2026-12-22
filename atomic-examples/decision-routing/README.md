# Decision Routing Example

A small support desk. One [decision](../../docs/guides/decisions.md) answers three things about each message (which team, how urgent, how frustrated), plain code picks the next step from the numbers, and an agent writes the answer.

## Getting Started

1. Clone the Atomic Agents repository:
   ```bash
   git clone https://github.com/eigenwise/atomic-agents
   ```

2. Navigate to the decision-routing directory:
   ```bash
   cd atomic-agents/atomic-examples/decision-routing
   ```

3. Install dependencies using uv:
   ```bash
   uv sync
   ```

4. Set up environment variables:
   Create a `.env` file in the `decision-routing` directory with:
   ```env
   OPENAI_API_KEY=your_openai_api_key
   # Optional: remove the # below to run the decision on Jev
   # TYPESAFE_API_KEY=your_typesafe_api_key
   ```

   `OPENAI_API_KEY` is always needed, for the agents that write. With `TYPESAFE_API_KEY` set the decision runs on TypeSafe's Jev, without it on OpenAI's gpt-6-luna.

5. Run the example:
   ```bash
   uv run python decision_routing/main.py
   ```

It runs four messages, which is four decisions and at most four short written answers.

## What happens to a message

1. `AtomicDecision` gets the message and the account notes, and fills in `Triage`: the team, the probability that it's urgent, and a frustration score from 0 (Calm) to 2 (Angry).
2. `choose_next_step` in `triage.py` picks, in this order:
   - frustration of 1.5 or higher, with a confidence of 0.5 or higher: it goes to a person and no agent answers
   - a probability under 0.75 for the picked team: an agent asks the customer what they mean
   - otherwise the picked team's agent answers
3. The writing agent also hears whether it's urgent (a probability of 0.5 or higher), so it can start with what the customer can do right now.

## Reading the printout

Each message gets a table with one block per question:

- **answer** is an option: a team, `true` or `false` for urgent, or a frustration level.
- **probability** is how likely the model thinks that option is, as a number and a bar.
- **confidence** is one number for how clear the whole answer is. A yes or no has none, the probability is all there is.

Below the table is what happened next: who answered and what they wrote, or that it went to a person.

## The limits are starting values

Nobody measured these. Take a pile of your own messages, label what should have happened to each one, and set the limits from that. Do it again when you switch models, because a limit tuned on one doesn't carry over to another.

Why each starts where it does:

- **0.75 for the team:** a wrong team costs the customer more than one short question back.
- **1.5 for frustration:** it's halfway between Annoyed (1) and Angry (2).
- **0.5 for the confidence of that score:** halfway between spread evenly and certain. That's TypeSafe's scale, OpenAI doesn't say how it computes its confidence.
- **0.5 for urgent:** more likely than not.

## Use your own teams

1. In `triage.py`, change the options of `team`. Each one is a `Literal` with a `Choice` that describes it, and that description is what the model reads.
2. In `agents.py`, give `build_agents` one agent per team, under the same name as the option. Update the question the `ask_the_customer` agent asks too.
3. In `main.py`, put your own messages and account notes in `MESSAGES`.
