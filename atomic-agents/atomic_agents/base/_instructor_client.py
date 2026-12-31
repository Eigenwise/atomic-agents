"""Say what to write when a config gets a client that Instructor hasn't wrapped."""

from collections.abc import Callable

from pydantic import BeforeValidator
from pydantic_core import PydanticCustomError

# The provider packages whose own client an Instructor function takes, by where the client's class is defined.
_WRAPPING_FUNCTIONS = {
    "anthropic": "from_anthropic",
    "botocore": "from_bedrock",
    "cerebras": "from_cerebras",
    "cohere": "from_cohere",
    "fireworks": "from_fireworks",
    "google.genai": "from_genai",
    "google.generativeai": "from_gemini",
    "groq": "from_groq",
    "litellm": "from_litellm",
    "mistralai": "from_mistral",
    "openai": "from_openai",
    "vertexai": "from_vertexai",
    "writerai": "from_writer",
    "xai_sdk": "from_xai",
}


def client_of_type(*accepted: type, or_else: Callable[[object], str]) -> BeforeValidator:
    """A validator for a `client` field that raises what `or_else` says about a client of another type."""

    def check(client: object) -> object:
        if not isinstance(client, accepted):
            raise PydanticCustomError("client_not_wrapped", "{problem}", {"problem": or_else(client)})
        return client

    return BeforeValidator(check)


def how_to_wrap_for_an_agent(client: object) -> str:
    needs = "wrapped by Instructor, which makes the model answer in your schema"
    client_type = type(client).__name__
    module = getattr(client, "__module__", None) or ""
    for package, function in _WRAPPING_FUNCTIONS.items():
        if module == package or module.startswith(f"{package}."):
            described = package if client_type in ("Client", "AsyncClient", "function") else client_type
            return f"This is a plain {described} client. An agent needs it {needs}: client=instructor.{function}(your_client)"
    return f"Got {client_type}. An agent needs a client {needs}, for example client=instructor.from_openai(openai.OpenAI())"


def how_to_make_for_a_decision(client: object) -> str:
    return (
        f"Got {type(client).__name__}. A decision needs an Instructor client in decisions mode: "
        'client=instructor.from_provider("openai/gpt-6-luna", mode=instructor.Mode.DECISIONS)'
    )
