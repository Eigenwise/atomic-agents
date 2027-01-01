import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx
import instructor
import openai
import pytest

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema
from atomic_agents.context import ChatHistory
from atomic_agents.utils.token_counter import TokenCountResult

ASYNC_METHODS = ("run_async", "run_async_stream")
EVERY_RUN_METHOD = ("run", "run_stream", *ASYNC_METHODS)
STREAMS = ("run_stream", "run_async_stream")


class Document(BaseIOSchema):
    """A document to summarize."""

    text: str


class Summary(BaseIOSchema):
    """The summary of a document."""

    text: str


class RepeatingModel:
    """Answers with the last document it was sent, and keeps what each request held."""

    def __init__(self) -> None:
        self.documents_per_request: list[list[str]] = []
        self.is_down = False

    def answer(self, request: httpx.Request) -> httpx.Response:
        if self.is_down:
            return httpx.Response(400, json={"error": {"message": "down"}})
        body = json.loads(request.content)
        documents = [json.loads(message["content"])["text"] for message in body["messages"] if message["role"] == "user"]
        self.documents_per_request.append(documents)
        function = {"name": "Summary", "arguments": json.dumps({"text": f"summary of {documents[-1]}"})}
        message = {"role": "assistant", "tool_calls": [{"index": 0, "id": "call", "type": "function", "function": function}]}
        streams = body.get("stream", False)
        choice = {"index": 0, "delta" if streams else "message": message, "finish_reason": "tool_calls"}
        completion = {"id": "completion", "created": 0, "model": "m", "object": "chat.completion", "choices": [choice]}
        if streams:
            events = f"data: {json.dumps(completion)}\n\ndata: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=events)
        return httpx.Response(200, json=completion)

    async def answer_async(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        return self.answer(request)

    def sync_client(self) -> instructor.Instructor:
        transport = httpx.Client(transport=httpx.MockTransport(self.answer))
        return instructor.from_openai(openai.OpenAI(api_key="not-used", http_client=transport))

    def async_client(self) -> instructor.AsyncInstructor:
        transport = httpx.AsyncClient(transport=httpx.MockTransport(self.answer_async))
        return instructor.from_openai(openai.AsyncOpenAI(api_key="not-used", http_client=transport))


@pytest.fixture
def model():
    return RepeatingModel()


class DirectModel(RepeatingModel):
    """Answers without a provider client in between, for tests with a great many runs."""

    def summarize(self, messages, **_):
        documents = [json.loads(message["content"])["text"] for message in messages if message["role"] == "user"]
        self.documents_per_request.append(documents)
        return Summary(text=f"summary of {documents[-1]}")

    async def summarize_async(self, messages, **_):
        await asyncio.sleep(0)
        return self.summarize(messages)

    def sync_client(self) -> instructor.Instructor:
        return instructor.Instructor(client=None, create=self.summarize)

    def async_client(self) -> instructor.AsyncInstructor:
        return instructor.AsyncInstructor(client=None, create=self.summarize_async)


def make_agent(model, method="run", agent_class=AtomicAgent[Document, Summary], **settings):
    client = model.async_client() if method in ASYNC_METHODS else model.sync_client()
    return agent_class(AgentConfig(client=client, model="test-model", **settings))


async def finish(agent, method, text, **keywords):
    call = getattr(agent, method)(Document(text=text), **keywords)
    match method:
        case "run":
            return call
        case "run_async":
            return await call
        case "run_stream":
            return list(call)[-1]
        case "run_async_stream":
            return [partial async for partial in call][-1]


def texts(history):
    return [message.content.text for message in history.history]


def assert_each_document_stood_alone(model, agent, documents, summaries):
    assert [summary.text for summary in summaries] == [f"summary of {document}" for document in documents]
    assert sorted(model.documents_per_request) == [[document] for document in documents]
    assert agent.history.history == []


DOCUMENTS = [f"document {number:04}" for number in range(1000)]


@pytest.mark.asyncio
async def test_a_thousand_documents_with_twenty_at_once_stay_apart():
    model = DirectModel()
    agent = make_agent(model, "run_async")
    twenty_at_once = asyncio.Semaphore(20)

    async def summarize(document):
        async with twenty_at_once:
            return await agent.run_async(Document(text=document), history=ChatHistory())

    summaries = await asyncio.gather(*map(summarize, DOCUMENTS))

    assert_each_document_stood_alone(model, agent, DOCUMENTS, summaries)


def test_a_thousand_documents_from_twenty_threads_stay_apart():
    model = DirectModel()
    agent = make_agent(model)
    usual_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        with ThreadPoolExecutor(max_workers=20) as threads:
            summaries = list(
                threads.map(lambda document: agent.run(Document(text=document), history=ChatHistory()), DOCUMENTS)
            )
    finally:
        sys.setswitchinterval(usual_interval)

    assert_each_document_stood_alone(model, agent, DOCUMENTS, summaries)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", EVERY_RUN_METHOD)
async def test_the_given_history_holds_the_exchange_and_the_agent_stays_as_it_was(model, method):
    agent = make_agent(model, method)
    await finish(agent, method, "remembered")
    messages, user_input = agent.messages, agent.current_user_input
    aside = ChatHistory()

    await finish(agent, method, "first", history=aside)
    await finish(agent, method, "second", history=aside)

    assert model.documents_per_request == [["remembered"], ["first"], ["first", "second"]]
    assert texts(aside) == ["first", "summary of first", "second", "summary of second"]
    assert texts(agent.history) == ["remembered", "summary of remembered"]
    assert agent.messages is messages
    assert agent.current_user_input is user_input


@pytest.mark.asyncio
@pytest.mark.parametrize("method", EVERY_RUN_METHOD)
async def test_a_failed_run_takes_its_turn_out_of_the_given_history(model, method):
    agent = make_agent(model, method)
    aside = ChatHistory()
    await finish(agent, method, "remembered")
    await finish(agent, method, "first", history=aside)
    model.is_down = True

    with pytest.raises(Exception, match="down"):
        await finish(agent, method, "second", history=aside)

    assert texts(aside) == ["first", "summary of first"]
    assert texts(agent.history) == ["remembered", "summary of remembered"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", STREAMS)
async def test_a_stream_stopped_halfway_takes_its_turn_out_of_the_given_history(model, method):
    agent = make_agent(model, method)
    aside = ChatHistory()
    await finish(agent, method, "remembered")
    stream = getattr(agent, method)(Document(text="stopped"), history=aside)

    if method == "run_stream":
        next(stream)
        assert texts(aside) == ["stopped"]
        stream.close()
    else:
        await anext(stream)
        assert texts(aside) == ["stopped"]
        await stream.aclose()

    assert texts(aside) == []
    assert texts(agent.history) == ["remembered", "summary of remembered"]


class OneTokenPerMessage:
    def count_context(self, model, system_messages, history_messages, tools=None):
        return TokenCountResult(
            total=len(history_messages), system_prompt=0, history=len(history_messages), tools=0, model=model
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", EVERY_RUN_METHOD)
async def test_the_token_limit_counts_and_trims_the_given_history(model, method, monkeypatch):
    monkeypatch.setattr("atomic_agents.agents.atomic_agent.get_token_counter", OneTokenPerMessage)
    agent = make_agent(model, method, max_context_tokens=3)
    aside = ChatHistory()
    await finish(agent, method, "remembered")
    await finish(agent, method, "also remembered")

    for text in ("first", "second", "third"):
        await finish(agent, method, text, history=aside)

    assert texts(aside) == ["second", "summary of second", "third", "summary of third"]
    assert len(texts(agent.history)) == 4
    assert agent.get_context_token_count().history == 4


def test_an_empty_history_counts_as_one_when_it_is_falsy(model):
    class SizedHistory(ChatHistory):
        def __len__(self):
            return len(self.history)

    agent = make_agent(model)
    aside = SizedHistory()
    assert not aside

    agent.run(Document(text="first"), history=aside)

    assert texts(aside) == ["first", "summary of first"]
    assert texts(agent.history) == []


@pytest.mark.parametrize(
    ("not_a_history", "named"),
    [([{"role": "user", "content": "a private text"}], "a list"), (ChatHistory, "the class ChatHistory")],
    ids=["list", "class"],
)
def test_something_else_than_a_history_says_what_to_pass(model, not_a_history, named):
    with pytest.raises(TypeError) as refused:
        make_agent(model).run(Document(text="first"), history=not_a_history)

    assert str(refused.value) == f"history takes a history object such as ChatHistory(), not {named}."
    assert model.documents_per_request == []


def test_a_subclass_keeps_its_run_and_its_steps(model):
    class CountingAgent(AtomicAgent[Document, Summary]):
        runs = 0

        def run(self, user_input=None, **keywords):
            self.runs += 1
            return super().run(user_input, **keywords)

        def _build_system_messages(self):
            return [{"role": "system", "content": f"{len(self.history.history)} messages so far"}]

    prompts = []
    agent = make_agent(model, agent_class=CountingAgent)
    agent.register_hook("completion:kwargs", lambda **keywords: prompts.append(keywords["messages"][0]["content"]))

    agent.run(Document(text="remembered"))
    agent.run(Document(text="aside"), history=ChatHistory())
    agent.run(Document(text="also remembered"))

    assert agent.runs == 3
    assert prompts == ["1 messages so far", "1 messages so far", "3 messages so far"]
