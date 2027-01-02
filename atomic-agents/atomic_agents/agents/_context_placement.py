"""Puts the context providers' text with the newest user message, so the chat before it stays the same from turn to turn.

Providers reuse a prompt from their cache up to the first difference. Text that changes in the system prompt stands before
the whole chat, so then nothing of it is reused.
"""

from typing import Any, Dict, List, Literal, Optional

from instructor import Provider

ContextPlacement = Literal["system_prompt", "newest_message"]

_OPENAI_HOSTS = ("api.openai.com", "openai.azure.com", "services.ai.azure.com", "cognitiveservices.azure.com")
_CLAUDE_CACHE_MARK = {"type": "ephemeral"}


def has_user_message(messages: List[Dict]) -> bool:
    return any(message["role"] == "user" for message in messages)


def with_newest_message(messages: List[Dict], context: str, client: Any, system_role: Optional[str]) -> List[Dict]:
    """
    Gives the messages with the context beside the newest user message. The given messages stay as they are.

    In front of the question is where small models read it best. OpenAI gets it behind the question: its newest models
    only reuse a chat up to the end of an earlier user message, or to a mark that its older models refuse.
    Claude only reuses a chat up to a mark, so there the end of the earlier chat gets one.
    See https://developers.openai.com/api/docs/guides/prompt-caching
    and https://platform.claude.com/docs/en/build-with-claude/prompt-caching

    Args:
        messages: The chat, with at least one user message.
        context: The context providers' text.
        client: The Instructor client the request goes to.
        system_role: The role for system messages, or None when the model takes none.
    """
    newest = max(index for index, message in enumerate(messages) if message["role"] == "user")
    earlier, question, later = messages[:newest], messages[newest], messages[newest + 1 :]

    if getattr(client, "provider", None) is Provider.ANTHROPIC:
        return [*_marked_for_claude(earlier), _in_front(context, question), *later]
    if system_role is not None and _talks_to_openai(client):
        return [*earlier, question, {"role": system_role, "content": context}, *later]
    return [*earlier, _in_front(context, question), *later]


def _talks_to_openai(client: Any) -> bool:
    """Whether requests go to OpenAI or Azure. Instructor names every server that speaks OpenAI's format "openai"."""
    if getattr(client, "provider", None) is Provider.AZURE_OPENAI:
        return True
    host = getattr(getattr(getattr(client, "client", None), "base_url", None), "host", None) or ""
    return any(host == known or host.endswith(f".{known}") for known in _OPENAI_HOSTS)


def _in_front(context: str, question: Dict) -> Dict:
    content = question["content"]
    if isinstance(content, str):
        return {**question, "content": f"{context}\n\n{content}"}
    parts = content if isinstance(content, list) else [content]
    # Claude refuses a message with text in front of its tool results.
    tool_results = sum(isinstance(part, dict) and part.get("type") == "tool_result" for part in parts)
    return {**question, "content": [*parts[:tool_results], context, *parts[tool_results:]]}


def _marked_for_claude(messages: List[Dict]) -> List[Dict]:
    """The messages with a cache mark on the last one that is plain text and stays in the chat."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        # Instructor moves system messages out of the chat, to the front.
        if message["role"] != "system" and isinstance(message["content"], str):
            part = {"type": "text", "text": message["content"], "cache_control": _CLAUDE_CACHE_MARK}
            return [*messages[:index], {**message, "content": [part]}, *messages[index + 1 :]]
    return messages
