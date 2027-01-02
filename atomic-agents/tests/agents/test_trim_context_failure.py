import json
from unittest.mock import Mock, patch

import instructor
import pytest

from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema, BasicChatOutputSchema
from atomic_agents.context import ChatHistory
from atomic_agents.utils.token_counter import TokenCountResult

SYSTEM_TOKENS = 10


def _count_context(model, system_messages, history_messages, tools):
    # One token per character of each message's chat_message, plus a fixed system prompt cost.
    history_tokens = sum(len(json.loads(message["content"])["chat_message"]) for message in history_messages)
    return TokenCountResult(
        total=SYSTEM_TOKENS + history_tokens, system_prompt=SYSTEM_TOKENS, history=history_tokens, tools=0, model=model
    )


def _client(is_async):
    client = Mock(spec=instructor.AsyncInstructor if is_async else instructor.Instructor)
    client.chat = Mock()
    client.chat.completions = Mock()
    return client


def _history_with_earlier_turns():
    history = ChatHistory()
    for text in ("first", "second"):
        history.initialize_turn()
        history.add_message("user", BasicChatInputSchema(chat_message=text))
        history.add_message("assistant", BasicChatOutputSchema(chat_message="ok"))
    return history


def _contents(history):
    return [message.content.chat_message for message in history.history]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["run", "run_stream", "run_async", "run_async_stream"])
@patch("atomic_agents.agents.atomic_agent.get_token_counter")
async def test_input_too_large_for_budget_keeps_earlier_turns(mock_get_token_counter, method):
    """When the new input can't fit even after dropping every older turn, nothing is trimmed."""
    mock_get_token_counter.return_value.count_context.side_effect = _count_context
    history = _history_with_earlier_turns()
    client = _client("async" in method)
    agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
        AgentConfig(client=client, model="test-model", history=history, max_context_tokens=30)
    )
    user_input = BasicChatInputSchema(chat_message="x" * 40)

    with pytest.raises(ValueError, match="max_context_tokens"):
        if method == "run":
            agent.run(user_input)
        elif method == "run_stream":
            list(agent.run_stream(user_input))
        elif method == "run_async":
            await agent.run_async(user_input)
        else:
            async for _ in agent.run_async_stream(user_input):
                pass

    client.chat.completions.create.assert_not_called()
    client.chat.completions.create_partial.assert_not_called()
    assert _contents(history) == ["first", "ok", "second", "ok"]


@patch("atomic_agents.agents.atomic_agent.get_token_counter")
def test_shorter_message_after_an_oversized_one_keeps_earlier_turns(mock_get_token_counter):
    mock_get_token_counter.return_value.count_context.side_effect = _count_context
    history = _history_with_earlier_turns()
    client = _client(False)
    client.chat.completions.create.return_value = BasicChatOutputSchema(chat_message="done")
    agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
        AgentConfig(client=client, model="test-model", history=history, max_context_tokens=30)
    )
    with pytest.raises(ValueError, match="max_context_tokens"):
        agent.run(BasicChatInputSchema(chat_message="x" * 40))

    agent.run(BasicChatInputSchema(chat_message="hi"))

    assert _contents(history) == ["first", "ok", "second", "ok", "hi", "done"]


@patch("atomic_agents.agents.atomic_agent.get_token_counter")
def test_trim_still_drops_only_the_turns_needed(mock_get_token_counter):
    mock_get_token_counter.return_value.count_context.side_effect = _count_context
    history = _history_with_earlier_turns()
    client = _client(False)
    client.chat.completions.create.return_value = BasicChatOutputSchema(chat_message="done")
    agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
        AgentConfig(client=client, model="test-model", history=history, max_context_tokens=30)
    )

    agent.run(BasicChatInputSchema(chat_message="y" * 12))

    sent = client.chat.completions.create.call_args.kwargs["messages"][1:]
    assert [json.loads(message["content"])["chat_message"] for message in sent] == ["second", "ok", "y" * 12]
    assert _contents(history) == ["second", "ok", "y" * 12, "done"]


class DictStore:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value


class PersistentHistory(ChatHistory):
    """The store-backed history from docs/guides/memory.md: copies share the store and deletions are saved."""

    def __init__(self, session_id, store, max_messages=None):
        super().__init__(max_messages=max_messages)
        self.session_id = session_id
        self.store = store
        self.deleted = []
        saved = store.get(session_id)
        if saved:
            self.load(saved)

    def add_message(self, role, content):
        super().add_message(role, content)
        self.store.put(self.session_id, self.dump())

    def delete_turn_id(self, turn_id):
        self.deleted.append(turn_id)
        super().delete_turn_id(turn_id)
        self.store.put(self.session_id, self.dump())

    def copy(self):
        new_history = PersistentHistory(self.session_id, self.store, max_messages=self.max_messages)
        new_history.load(self.dump())
        new_history.current_turn_id = self.current_turn_id
        return new_history


def _persistent_history_with_earlier_turns():
    store = DictStore()
    history = PersistentHistory("session", store)
    for text in ("first", "second"):
        history.initialize_turn()
        history.add_message("user", BasicChatInputSchema(chat_message=text))
        history.add_message("assistant", BasicChatOutputSchema(chat_message="ok"))
    return history, store


@patch("atomic_agents.agents.atomic_agent.get_token_counter")
def test_failed_trim_keeps_stored_history(mock_get_token_counter):
    """A history that saves deletions to a store must not lose turns there when trimming fails."""
    mock_get_token_counter.return_value.count_context.side_effect = _count_context
    history, store = _persistent_history_with_earlier_turns()
    agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
        AgentConfig(client=_client(False), model="test-model", history=history, max_context_tokens=30)
    )

    with pytest.raises(ValueError, match="max_context_tokens"):
        agent.run(BasicChatInputSchema(chat_message="x" * 40))

    assert _contents(PersistentHistory("session", store)) == ["first", "ok", "second", "ok"]


@patch("atomic_agents.agents.atomic_agent.get_token_counter")
def test_successful_trim_deletes_from_stored_history(mock_get_token_counter):
    mock_get_token_counter.return_value.count_context.side_effect = _count_context
    history, store = _persistent_history_with_earlier_turns()
    first_turn_id = history.history[0].turn_id
    client = _client(False)
    client.chat.completions.create.return_value = BasicChatOutputSchema(chat_message="done")
    agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
        AgentConfig(client=client, model="test-model", history=history, max_context_tokens=30)
    )

    agent.run(BasicChatInputSchema(chat_message="y" * 12))

    assert history.deleted == [first_turn_id]
    assert _contents(PersistentHistory("session", store)) == ["second", "ok", "y" * 12, "done"]


class ShortenedHistory(ChatHistory):
    """Sends every message but the latest cut to its first character. Overrides get_history() but not copy()."""

    def get_history(self):
        messages = super().get_history()
        for message in messages[:-1]:
            content = json.loads(message["content"])
            content["chat_message"] = content["chat_message"][:1]
            message["content"] = json.dumps(content)
        return messages


@patch("atomic_agents.agents.atomic_agent.get_token_counter")
def test_trim_counts_through_the_history_own_get_history(mock_get_token_counter):
    mock_get_token_counter.return_value.count_context.side_effect = _count_context
    history = ShortenedHistory()
    for text in ("first", "second"):
        history.initialize_turn()
        history.add_message("user", BasicChatInputSchema(chat_message=text))
        history.add_message("assistant", BasicChatOutputSchema(chat_message="ok"))
    client = _client(False)
    client.chat.completions.create.return_value = BasicChatOutputSchema(chat_message="done")
    agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
        AgentConfig(client=client, model="test-model", history=history, max_context_tokens=30)
    )

    # 10 system + 1 + 1 + 1 + 1 + 18 = 32 tokens; dropping the first turn alone gets it to 30.
    agent.run(BasicChatInputSchema(chat_message="y" * 18))

    assert _contents(history) == ["second", "ok", "y" * 18, "done"]
