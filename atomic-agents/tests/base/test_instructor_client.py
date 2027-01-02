import instructor
import openai
import pytest
from pydantic import ValidationError

from atomic_agents import AgentConfig, DecisionConfig
from atomic_agents.base._instructor_client import _WRAPPING_FUNCTIONS, how_to_wrap_for_an_agent


def problem_with(config_class, client, **options):
    with pytest.raises(ValidationError) as raised:
        config_class(client=client, **options)
    (error,) = raised.value.errors()
    assert error["loc"] == ("client",)
    return error["msg"]


@pytest.mark.parametrize("client_class", [openai.OpenAI, openai.AsyncOpenAI])
def test_a_plain_provider_client_names_the_function_that_wraps_it(client_class):
    assert problem_with(AgentConfig, client_class(api_key="not-used"), model="m") == (
        f"This is a plain {client_class.__name__} client. An agent needs it wrapped by Instructor, "
        "which makes the model answer in your schema: client=instructor.from_openai(your_client)"
    )


@pytest.mark.parametrize(
    ("module", "class_name", "described", "function"),
    [
        ("anthropic._client", "Anthropic", "Anthropic", "from_anthropic"),
        ("groq._client", "Groq", "Groq", "from_groq"),
        ("google.genai.client", "Client", "google.genai", "from_genai"),
        ("mistralai.sdk", "Mistral", "Mistral", "from_mistral"),
    ],
)
def test_the_function_follows_the_package_of_the_client(module, class_name, described, function):
    client = type(class_name, (), {"__module__": module})()

    assert how_to_wrap_for_an_agent(client).startswith(f"This is a plain {described} client.")
    assert how_to_wrap_for_an_agent(client).endswith(f"client=instructor.{function}(your_client)")


def test_every_function_named_is_one_instructor_has():
    assert set(_WRAPPING_FUNCTIONS.values()) <= set(instructor._LAZY_IMPORTS)


def test_something_that_is_no_provider_client_gets_an_example():
    assert problem_with(AgentConfig, "gpt-6-luna", model="m") == (
        "Got str. An agent needs a client wrapped by Instructor, which makes the model answer in your schema, "
        "for example client=instructor.from_openai(openai.OpenAI())"
    )


@pytest.mark.parametrize(
    "client",
    [openai.OpenAI(api_key="not-used"), instructor.from_openai(openai.OpenAI(api_key="not-used"))],
    ids=["plain", "not in decisions mode"],
)
def test_a_decision_says_how_to_make_its_client(client):
    assert problem_with(DecisionConfig, client) == (
        f"Got {type(client).__name__}. A decision needs an Instructor client in decisions mode: "
        'client=instructor.from_provider("openai/gpt-6-luna", mode=instructor.Mode.DECISIONS)'
    )


def test_a_wrapped_client_is_taken_as_it_is():
    client = instructor.from_openai(openai.AsyncOpenAI(api_key="not-used"))

    assert AgentConfig(client=client, model="m").client is client
