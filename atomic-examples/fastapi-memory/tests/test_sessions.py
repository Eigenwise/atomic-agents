"""Offline session tests: the app runs in process and only the provider's completions are mocked."""

from unittest.mock import AsyncMock, Mock

import instructor
import openai
import pytest
from atomic_agents import AgentConfig, AtomicAgent
from fastapi.testclient import TestClient

from fastapi_memory import main as api
from fastapi_memory.lib.schemas import ChatRequest, ChatResponse


@pytest.fixture
def created_agents(monkeypatch):
    created = []

    def create_offline_agent():
        client = instructor.from_openai(openai.AsyncOpenAI(api_key="offline-placeholder"))
        agent = AtomicAgent[ChatRequest, ChatResponse](AgentConfig(client=client, model="gpt-6-luna"))
        answer = ChatResponse(response="offline answer", session_id="unused")

        async def answer_chunks(**kwargs):
            yield answer

        create = AsyncMock(return_value=answer)
        create_partial = Mock(side_effect=answer_chunks)
        monkeypatch.setattr(client, "create", create)
        monkeypatch.setattr(client, "create_partial", create_partial)
        created.append((agent, create, create_partial))
        return agent

    monkeypatch.setattr(api, "create_async_chat_agent", create_offline_agent)
    return created


@pytest.fixture
def client(created_agents):
    with TestClient(api.app) as client:
        yield client


def create_session(client, user_id="alice"):
    response = client.post(f"/users/{user_id}/sessions")
    assert response.status_code == 200
    return response.json()["session_id"]


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
def test_missing_session_id_returns_400_without_creating_an_agent(client, created_agents, endpoint):
    response = client.post(endpoint, json={"user_id": "alice", "message": "hello"})
    assert response.status_code == 400
    assert not created_agents


def test_empty_session_is_listed_and_deletable_without_an_agent(client, created_agents):
    session_id = create_session(client)
    assert [item["session_id"] for item in client.get("/users/alice/sessions").json()["sessions"]] == [session_id]
    assert client.get(f"/users/alice/sessions/{session_id}/history").json()["messages"] == []
    assert client.delete(f"/users/alice/sessions/{session_id}").status_code == 200
    assert client.get("/users/alice/sessions").json()["sessions"] == []
    assert client.delete(f"/users/alice/sessions/{session_id}").status_code == 404
    assert not created_agents


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
def test_chat_does_not_create_an_unknown_session(client, created_agents, endpoint):
    response = client.post(endpoint, json={"user_id": "alice", "session_id": "unknown", "message": "hello"})
    assert response.status_code == 404
    assert client.get("/users/alice/sessions").json()["sessions"] == []
    assert not created_agents


def test_history_of_unknown_session_is_404_and_stores_nothing(client):
    assert client.get("/users/alice/sessions/unknown/history").status_code == 404
    assert api.conversation_history.get("alice", {}) == {}


@pytest.mark.parametrize("first_endpoint,second_endpoint", [("/chat", "/chat/stream"), ("/chat/stream", "/chat")])
def test_both_response_modes_share_one_model_history(client, created_agents, first_endpoint, second_endpoint):
    session_id = create_session(client)
    payload = {"user_id": "alice", "session_id": session_id, "message": "Remember ALPHA42"}
    assert client.post(first_endpoint, json=payload).status_code == 200
    assert client.post(second_endpoint, json={**payload, "message": "What was the code?"}).status_code == 200

    displayed_history = client.get(f"/users/alice/sessions/{session_id}/history").json()["messages"]
    assert [message["role"] for message in displayed_history] == ["user", "assistant", "user", "assistant"]

    assert len(created_agents) == 1
    agent, create, create_partial = created_agents[0]
    second_model_call = create_partial.call_args if second_endpoint == "/chat/stream" else create.call_args
    assert "ALPHA42" in str(second_model_call.kwargs["messages"])
    assert agent.history.get_message_count() == 4


def test_sessions_are_isolated_and_a_deleted_session_cannot_be_reused(client, created_agents):
    first_session_id = create_session(client)
    second_session_id = create_session(client)
    client.post("/chat", json={"user_id": "alice", "session_id": first_session_id, "message": "private ALPHA42"})
    client.post("/chat", json={"user_id": "alice", "session_id": second_session_id, "message": "new conversation"})

    _, second_session_create, _ = created_agents[-1]
    assert "ALPHA42" not in str(second_session_create.call_args.kwargs["messages"])
    assert client.get(f"/users/bob/sessions/{first_session_id}/history").status_code == 404
    assert client.delete(f"/users/alice/sessions/{first_session_id}").status_code == 200
    reuse = client.post("/chat", json={"user_id": "alice", "session_id": first_session_id, "message": "reuse"})
    assert reuse.status_code == 404
