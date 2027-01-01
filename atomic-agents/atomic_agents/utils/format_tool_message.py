import json
import uuid
import warnings
from pydantic import BaseModel
from typing import Any


def format_tool_message(tool_call: BaseModel, tool_id: str | None = None) -> dict[str, Any]:
    """
    Formats a message for a tool call, using Pydantic's JSON representations for arguments.

    Deprecated: it will be removed in atomic-agents 3.0. Build the tool call dict yourself,
    with `tool_call.model_dump_json()` as its arguments.

    Args:
        tool_call (BaseModel): The Pydantic model instance representing the tool call.
        tool_id (str, optional): The unique identifier for the tool call. If not provided, a random UUID will be generated.

    Returns:
        dict[str, Any]: A formatted message dictionary for the tool call.
    """
    warnings.warn(
        "format_tool_message is deprecated and will be removed in atomic-agents 3.0. "
        "Build the tool call dict yourself, with tool_call.model_dump_json() as its arguments.",
        DeprecationWarning,
        stacklevel=2,
    )
    if tool_id is None:
        tool_id = str(uuid.uuid4())

    # Use the same schema title that Instructor advertises as the function name.
    tool_name = tool_call.__class__.model_json_schema().get("title", tool_call.__class__.__name__)
    return {
        "id": tool_id,
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(tool_call.model_dump(mode="json"), separators=(", ", ": ")),
        },
    }
