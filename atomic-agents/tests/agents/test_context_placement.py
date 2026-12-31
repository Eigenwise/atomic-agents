"""Where the context providers' text goes in a request, read from what a real Instructor client sends."""

import json

import httpx
import instructor
import openai
import pytest
from instructor.processing.multimodal import Image
from pydantic import ValidationError

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BasicChatInputSchema, BasicChatOutputSchema
from atomic_agents.context import BaseDynamicContextProvider, BaseSystemPromptGenerator, ChatHistory, SystemPromptGenerator

HEADING = "# EXTRA INFORMATION AND CONTEXT"
OPENAI = "https://api.openai.com/v1"
AZURE = "https://parcels.openai.azure.com/openai/v1"
AZURE_FOUNDRY = "https://parcels.services.ai.azure.com/openai/v1"
AZURE_COGNITIVE_SERVICES = "https://parcels.cognitiveservices.azure.com/openai/v1"
LOCAL_SERVER = "http://localhost:11434/v1"
CACHE_MARK = {"type": "ephemeral"}


class Clock(BaseDynamicContextProvider):
    def __init__(self, time: str = "09:00"):
        super().__init__(title="Clock")
        self.time = time

    def get_info(self) -> str:
        return f"It is {self.time}." if self.time else ""


class PhotoQuestion(BaseIOSchema):
    """A question about a photo."""

    question: str
    photo: Image


class Requests:
    """A fake provider that keeps every request body and answers "ok"."""

    def __init__(self):
        self.bodies = []

    @property
    def newest(self) -> dict:
        return self.bodies[-1]

    def openai_client(self, base_url: str = OPENAI, **options) -> instructor.Instructor:
        transport = httpx.MockTransport(self._answer_as_openai)
        return instructor.from_openai(
            openai.OpenAI(api_key="test", base_url=base_url, http_client=httpx.Client(transport=transport)), **options
        )

    def claude_client_without_its_sdk(self, base_url: str = LOCAL_SERVER) -> instructor.Instructor:
        client = self.openai_client(base_url)
        client.provider = instructor.Provider.ANTHROPIC
        return client

    def claude_client(self) -> instructor.Instructor:
        anthropic = pytest.importorskip("anthropic")
        httpx2 = pytest.importorskip("httpx2")

        def answer(request):
            self.bodies.append(json.loads(request.content))
            content = [{"type": "tool_use", "id": "call", "name": "BasicChatOutputSchema", "input": {"chat_message": "ok"}}]
            usage = {"input_tokens": 1, "output_tokens": 1}
            message = {"id": "message", "type": "message", "role": "assistant", "model": "m", "content": content}
            return httpx2.Response(200, json={**message, "stop_reason": "tool_use", "stop_sequence": None, "usage": usage})

        http_client = httpx2.Client(transport=httpx2.MockTransport(answer))
        return instructor.from_anthropic(anthropic.Anthropic(api_key="test", http_client=http_client))

    def _answer_as_openai(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        function = {"name": "BasicChatOutputSchema", "arguments": json.dumps({"chat_message": "ok"})}
        message = {"role": "assistant", "tool_calls": [{"id": "call", "type": "function", "function": function}]}
        choices = [{"index": 0, "message": message, "finish_reason": "tool_calls"}]
        return httpx.Response(
            200, json={"id": "completion", "object": "chat.completion", "created": 0, "model": "m", "choices": choices}
        )


@pytest.fixture
def requests() -> Requests:
    return Requests()


def make_agent(client, clock: Clock, **options) -> AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema]:
    generator = SystemPromptGenerator(background=["You help."], context_providers={"clock": clock})
    settings = {"system_prompt_generator": generator, "context_placement": "newest_message", **options}
    return AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](AgentConfig(client=client, model="m", **settings))


class StoredHistory(ChatHistory):
    """A history that hands out the messages it was made with."""

    def __init__(self, messages):
        super().__init__()
        self.messages = messages

    def get_history(self):
        return self.messages


def said(text: str) -> str:
    return BasicChatInputSchema(chat_message=text).model_dump_json()


def test_without_the_option_the_context_stays_in_the_system_prompt(requests):
    agent = make_agent(requests.openai_client(), Clock(), context_placement="system_prompt")

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    system_prompt, question = requests.newest["messages"]
    assert system_prompt["content"].endswith(f"{HEADING}\n## Clock\nIt is 09:00.")
    assert question == {"role": "user", "content": said("Hello")}


def test_the_system_prompt_is_the_default():
    assert AgentConfig.model_fields["context_placement"].default == "system_prompt"


def test_an_unknown_placement_is_refused(requests):
    with pytest.raises(ValidationError, match="newest_message"):
        make_agent(requests.openai_client(), Clock(), context_placement="newest")


@pytest.mark.parametrize("base_url", [OPENAI, "https://eu.api.openai.com/v1", AZURE, AZURE_FOUNDRY, AZURE_COGNITIVE_SERVICES])
def test_at_openai_the_context_is_a_system_message_behind_the_question(requests, base_url):
    agent = make_agent(requests.openai_client(base_url), Clock())

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    system_prompt, question, context = requests.newest["messages"]
    assert HEADING not in system_prompt["content"]
    assert question == {"role": "user", "content": said("Hello")}
    assert context == {"role": "system", "content": f"{HEADING}\n## Clock\nIt is 09:00."}


def test_an_azure_client_behind_an_address_of_its_own_gets_the_context_behind_the_question(requests):
    client = requests.openai_client("https://models.parcels.example.org/v1")
    client.provider = instructor.Provider.AZURE_OPENAI
    agent = make_agent(client, Clock())

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    assert [message["role"] for message in requests.newest["messages"]] == ["system", "user", "system"]


def test_the_context_behind_the_question_has_the_role_of_the_system_prompt(requests):
    agent = make_agent(requests.openai_client(), Clock(), system_role="developer")

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    assert [message["role"] for message in requests.newest["messages"]] == ["developer", "user", "developer"]


@pytest.mark.parametrize("base_url", [LOCAL_SERVER, "https://openrouter.ai/api/v1", "https://api.openai.com.example.org/v1"])
def test_at_another_provider_the_context_is_in_front_of_the_question(requests, base_url):
    agent = make_agent(requests.openai_client(base_url), Clock())

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    system_prompt, question = requests.newest["messages"]
    assert HEADING not in system_prompt["content"]
    assert question == {"role": "user", "content": f"{HEADING}\n## Clock\nIt is 09:00.\n\n{said('Hello')}"}


@pytest.mark.parametrize("base_url", [OPENAI, LOCAL_SERVER])
def test_a_next_turn_repeats_the_earlier_chat_word_for_word_with_only_the_newest_context(requests, base_url):
    clock = Clock("09:00")
    agent = make_agent(requests.openai_client(base_url), clock)

    agent.run(BasicChatInputSchema(chat_message="First"))
    clock.time = "10:00"
    agent.run(BasicChatInputSchema(chat_message="Second"))
    clock.time = "11:00"
    agent.run(BasicChatInputSchema(chat_message="Third"))

    second, third = (body["messages"] for body in requests.bodies[1:])
    unchanged = second[:3]
    assert [message["role"] for message in unchanged] == ["system", "user", "assistant"]
    assert third[:3] == unchanged
    assert third[3] == {"role": "user", "content": said("Second")}
    assert "11:00" in json.dumps(third) and "10:00" not in json.dumps(third)


def test_the_context_never_enters_the_history(requests):
    agent = make_agent(requests.openai_client(LOCAL_SERVER), Clock())

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    assert HEADING not in agent.history.dump()


@pytest.mark.parametrize("make_client", ["claude_client", "claude_client_without_its_sdk"])
def test_claude_gets_a_cache_mark_where_the_earlier_chat_ends(requests, make_client):
    agent = make_agent(getattr(requests, make_client)(), Clock(), model_api_parameters={"max_tokens": 100})

    agent.run(BasicChatInputSchema(chat_message="First"))
    agent.run(BasicChatInputSchema(chat_message="Second"))

    first, answer, question = requests.newest["messages"][-3:]
    answered = BasicChatOutputSchema(chat_message="ok").model_dump_json()
    assert first == {"role": "user", "content": said("First")}
    assert answer["content"] == [{"type": "text", "text": answered, "cache_control": CACHE_MARK}]
    assert question["content"] == f"{HEADING}\n## Clock\nIt is 09:00.\n\n{said('Second')}"


def test_claude_on_azure_is_still_treated_as_claude(requests):
    agent = make_agent(requests.claude_client_without_its_sdk(AZURE_FOUNDRY), Clock())

    agent.run(BasicChatInputSchema(chat_message="First"))
    agent.run(BasicChatInputSchema(chat_message="Second"))

    _, _, answer, question = requests.newest["messages"]
    assert answer["content"][0]["cache_control"] == CACHE_MARK
    assert question["content"].startswith(HEADING)


def test_claude_gets_the_cache_mark_on_the_last_earlier_message_that_is_plain_text(requests):
    picture = {"type": "image_url", "image_url": {"url": "https://example.com/box.png"}}
    history = StoredHistory(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": [picture]},
            {"role": "user", "content": "Broken?"},
        ]
    )

    make_agent(requests.claude_client_without_its_sdk(), Clock(), history=history).run()

    _, _, answer, photo, _ = requests.newest["messages"]
    assert answer["content"] == [{"type": "text", "text": "Hi", "cache_control": CACHE_MARK}]
    assert photo["content"] == [picture]


def test_the_context_goes_behind_the_tool_results_claude_wants_first(requests):
    result = {"type": "tool_result", "tool_use_id": "call", "content": "3 parcels"}
    history = StoredHistory([{"role": "user", "content": [result, {"type": "text", "text": "Which?"}]}])

    make_agent(requests.claude_client_without_its_sdk(), Clock(), history=history).run()

    first, context, question = requests.newest["messages"][-1]["content"]
    assert first == result
    assert "It is 09:00." in context["text"]
    assert question["text"] == "Which?"


def test_claude_gets_no_cache_mark_without_an_earlier_chat(requests):
    agent = make_agent(requests.claude_client_without_its_sdk(), Clock())

    agent.run(BasicChatInputSchema(chat_message="First"))

    assert "cache_control" not in json.dumps(requests.newest)


def test_claude_never_gets_the_cache_mark_on_a_tool_result_that_moves_to_the_system_prompt(requests):
    agent = make_agent(requests.claude_client_without_its_sdk(), Clock())

    agent.run(BasicChatInputSchema(chat_message="First"))
    agent.add_tool_result(BasicChatOutputSchema(chat_message="a result"))
    agent.run(BasicChatInputSchema(chat_message="Second"))

    _, _, answer, result, _ = requests.newest["messages"]
    assert answer["content"][0]["cache_control"] == CACHE_MARK
    assert result["role"] == "system" and "cache_control" not in json.dumps(result)


@pytest.mark.parametrize("base_url", [OPENAI, LOCAL_SERVER])
def test_a_question_with_an_image_keeps_the_image(requests, base_url):
    photo = Image.from_url("https://example.com/box.png")
    client = requests.openai_client(base_url)
    generator = SystemPromptGenerator(background=["You help."], context_providers={"clock": Clock()})
    config = AgentConfig(client=client, model="m", system_prompt_generator=generator, context_placement="newest_message")

    AtomicAgent[PhotoQuestion, BasicChatOutputSchema](config).run(PhotoQuestion(question="Broken?", photo=photo))

    question = next(message for message in requests.newest["messages"] if message["role"] == "user")
    assert [part["type"] for part in question["content"]][-2:] == ["text", "image_url"]
    assert json.dumps(requests.newest["messages"]).count("It is 09:00.") == 1


def test_a_message_that_is_only_an_image_keeps_the_image(requests):
    history = StoredHistory([{"role": "user", "content": Image.from_url("https://example.com/box.png")}])

    make_agent(requests.openai_client(LOCAL_SERVER), Clock(), history=history).run()

    assert [part["type"] for part in requests.newest["messages"][-1]["content"]] == ["text", "image_url"]


def test_a_run_without_input_puts_the_context_with_the_last_user_message(requests):
    agent = make_agent(requests.openai_client(), Clock())
    agent.run(BasicChatInputSchema(chat_message="Look it up"))
    agent.add_tool_result(BasicChatOutputSchema(chat_message="a result"))

    agent.run()

    _, question, context, answer, result = requests.newest["messages"]
    assert (question["role"], context["role"], answer["role"], result["role"]) == ("user", "system", "assistant", "system")
    assert "It is 09:00." in context["content"]


def test_a_chat_without_a_user_message_keeps_the_context_in_the_system_prompt(requests):
    agent = make_agent(requests.openai_client(), Clock())

    agent.run()

    (system_prompt,) = requests.newest["messages"]
    assert "It is 09:00." in system_prompt["content"]


def test_a_provider_with_nothing_to_say_adds_nothing(requests):
    agent = make_agent(requests.openai_client(), Clock(time=""))

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    assert [message["role"] for message in requests.newest["messages"]] == ["system", "user"]
    assert HEADING not in json.dumps(requests.newest["messages"])


def test_without_a_system_role_the_context_still_reaches_the_model(requests):
    agent = make_agent(requests.openai_client(), Clock(), system_role=None)

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    (question,) = requests.newest["messages"]
    assert question["role"] == "user" and "It is 09:00." in question["content"]


def test_a_history_that_hands_out_its_own_messages_is_left_as_it_was(requests):
    stored = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Bye"}]

    agent = make_agent(requests.openai_client(LOCAL_SERVER), Clock(), history=StoredHistory(stored))

    agent.run()

    assert [message["content"] for message in stored] == ["Hello", "Hi", "Bye"]


@pytest.mark.parametrize("placement", ["system_prompt", "newest_message"])
@pytest.mark.parametrize("sequence", [tuple, iter])
def test_a_history_may_hand_out_any_sequence_of_messages(requests, placement, sequence):
    history = StoredHistory(sequence([{"role": "user", "content": "Hello"}]))

    make_agent(requests.openai_client(LOCAL_SERVER), Clock(), history=history, context_placement=placement).run()

    assert [message["role"] for message in requests.newest["messages"]] == ["system", "user"]


def test_a_generator_with_its_own_kind_of_generate_context_still_writes_the_whole_system_prompt():
    class SearchPrompt(SystemPromptGenerator):
        def generate_context(self, query: str) -> str:
            return f"Results for {query}"

    assert SearchPrompt(context_providers={"clock": Clock()}).generate_prompt().endswith(f"{HEADING}\n## Clock\nIt is 09:00.")


def test_a_generator_with_its_own_layout_keeps_its_prompt_and_can_lay_out_the_context(requests):
    class ParcelPrompt(BaseSystemPromptGenerator):
        def generate_prompt(self) -> str:
            return "\n".join(["Sort parcels.", *(provider.get_info() for provider in self.context_providers.values())])

        def generate_context(self) -> str:
            return "NOW: " + " ".join(provider.get_info() for provider in self.context_providers.values())

    generator = ParcelPrompt(context_providers={"clock": Clock()})
    agent = make_agent(requests.openai_client(), Clock(), system_prompt_generator=generator)

    agent.run(BasicChatInputSchema(chat_message="Hello"))

    system_prompt, _, context = requests.newest["messages"]
    assert system_prompt["content"] == "Sort parcels."
    assert context["content"] == "NOW: It is 09:00."
    assert list(generator.context_providers) == ["clock"]


def test_a_subclass_that_adds_to_the_system_message_still_does(requests):
    class SignedAgent(AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema]):
        def _build_system_messages(self):
            return [*super()._build_system_messages(), {"role": "system", "content": "Signed."}]

    generator = SystemPromptGenerator(background=["You help."], context_providers={"clock": Clock()})
    config = AgentConfig(client=requests.openai_client(), model="m", system_prompt_generator=generator)

    SignedAgent(config.model_copy(update={"context_placement": "newest_message"})).run(
        BasicChatInputSchema(chat_message="Hello")
    )

    system_prompt, signature, _, context = requests.newest["messages"]
    assert signature["content"] == "Signed."
    assert HEADING not in system_prompt["content"] and HEADING in context["content"]


def test_without_the_option_the_system_prompt_is_written_before_the_history_is_read(requests):
    class Summary(BaseDynamicContextProvider):
        def get_info(self) -> str:
            history.add_message("assistant", BasicChatOutputSchema(chat_message="Summed up."))
            return "The chat so far."

    history = ChatHistory()
    generator = SystemPromptGenerator(context_providers={"summary": Summary("Summary")})
    config = AgentConfig(client=requests.openai_client(), model="m", history=history, system_prompt_generator=generator)

    AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](config).run(BasicChatInputSchema(chat_message="Hello"))

    assert "Summed up." in requests.newest["messages"][-1]["content"]


@pytest.mark.parametrize("system_role", ["system", None])
def test_the_token_count_includes_the_context(requests, system_role):
    def count(time: str) -> int:
        return make_agent(requests.openai_client(), Clock(time), system_role=system_role).get_context_token_count().total

    assert count("nine o'clock in the morning on a rainy Tuesday") > count("nine")


def test_the_token_count_leaves_out_context_that_is_not_sent(requests):
    def count(time: str) -> int:
        agent = make_agent(requests.openai_client(), Clock(time), system_role=None, context_placement="system_prompt")
        return agent.get_context_token_count().total

    assert count("nine o'clock in the morning on a rainy Tuesday") == count("nine")
