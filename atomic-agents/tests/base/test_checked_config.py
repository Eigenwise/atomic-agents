import os
from typing import Optional
import warnings

import instructor
import openai
import pydantic
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field, model_validator
import pytest

import atomic_agents
from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema, BasicChatOutputSchema, DecisionConfig
from atomic_agents.base import BasePromptConfig, BaseResourceConfig, BaseToolConfig


@pytest.fixture
def client():
    return instructor.from_openai(openai.OpenAI(api_key="test-key"))


@pytest.fixture
def decisions_client():
    return instructor.from_openai(openai.OpenAI(api_key="test-key"), mode=instructor.Mode.DECISIONS, model="gpt-6-luna")


class SearchToolConfig(BaseToolConfig):
    """A tool's own config."""

    base_url: str = ""
    max_results: int = 10


def messages_from(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return [str(warning.message) for warning in caught]


@pytest.mark.parametrize(
    "written, looks_like",
    [
        ("modell", "model"),
        ("modle", "model"),
        ("max_context_token", "max_context_tokens"),
        ("sytem_prompt_generator", "system_prompt_generator"),
        ("system_prompt", "system_prompt_generator"),
    ],
)
def test_misspelled_agent_option_names_the_one_it_looks_like(client, written, looks_like):
    messages = messages_from(lambda: AgentConfig(client=client, model="gpt-6-luna", **{written: 1}))

    assert messages == [
        f"AgentConfig has no option '{written}', so it's ignored. Did you mean '{looks_like}'? This becomes an error in 3.0."
    ]


@pytest.mark.parametrize(
    "setting, value",
    [("temperature", 0), ("max_tokens", 500), ("reasoning_effort", "low")],
)
def test_provider_setting_points_at_model_api_parameters(client, setting, value):
    messages = messages_from(lambda: AgentConfig(client=client, model="gpt-6-luna", **{setting: value}))

    assert messages == [
        f"AgentConfig has no option '{setting}', so it's ignored. "
        f"Pass model_api_parameters={{'{setting}': ...}} instead. This becomes an error in 3.0."
    ]


def test_misspelled_provider_setting_is_named_and_placed(client):
    messages = messages_from(lambda: AgentConfig(client=client, model="gpt-6-luna", temperatur=0))

    assert messages == [
        "AgentConfig has no option 'temperatur', so it's ignored. Did you mean 'temperature'? "
        "Pass model_api_parameters={'temperature': ...} instead. This becomes an error in 3.0."
    ]


def test_value_never_stands_in_the_warning(client):
    messages = messages_from(lambda: AgentConfig(client=client, model="gpt-6-luna", auth_token="sk-secret"))

    assert len(messages) == 1
    assert "sk-secret" not in messages[0]


def test_warning_points_at_a_package_whose_name_starts_like_ours():
    neighbour = f"{os.path.dirname(atomic_agents.__file__)}_app{os.sep}main.py"

    with pytest.warns(FutureWarning) as caught:
        exec(compile("BaseToolConfig(titel='Search')", neighbour, "exec"), {"BaseToolConfig": BaseToolConfig})

    assert [warning.filename for warning in caught] == [neighbour]


def test_name_that_looks_like_nothing_gets_no_guess(client):
    messages = messages_from(lambda: AgentConfig(client=client, model="gpt-6-luna", banana=1))

    assert messages == ["AgentConfig has no option 'banana', so it's ignored. This becomes an error in 3.0."]


def test_unknown_option_is_still_ignored(client):
    with pytest.warns(FutureWarning):
        config = AgentConfig(client=client, model="gpt-6-luna", modell="other")

    assert config.model == "gpt-6-luna"
    assert "modell" not in config.model_dump()


@pytest.mark.parametrize("config_class", [BaseToolConfig, BaseResourceConfig, BasePromptConfig, SearchToolConfig])
def test_component_configs_name_the_option(config_class):
    messages = messages_from(lambda: config_class(titel="Search"))

    assert messages == [
        f"{config_class.__name__} has no option 'titel', so it's ignored. Did you mean 'title'? This becomes an error in 3.0."
    ]


def test_tool_config_points_nowhere_for_a_provider_setting():
    messages = messages_from(lambda: SearchToolConfig(temperature=0, max_result=3))

    assert messages == [
        "SearchToolConfig has no option 'temperature', so it's ignored. This becomes an error in 3.0.",
        "SearchToolConfig has no option 'max_result', so it's ignored. Did you mean 'max_results'? "
        "This becomes an error in 3.0.",
    ]


def test_decision_config_names_the_option(decisions_client):
    messages = messages_from(lambda: DecisionConfig(client=decisions_client, nmae="router"))

    assert messages == [
        "DecisionConfig has no option 'nmae', so it's ignored. Did you mean 'name'? This becomes an error in 3.0."
    ]


def test_right_configs_warn_about_nothing(client, decisions_client):
    def build():
        AgentConfig(client=client, model="gpt-6-luna", model_api_parameters={"temperature": 0})
        DecisionConfig(client=decisions_client, name="router")
        SearchToolConfig(title="Search", base_url="http://localhost", max_results=3)
        BaseResourceConfig(description="A resource")
        BasePromptConfig()

    assert messages_from(build) == []


@pytest.mark.parametrize(
    "build",
    [
        lambda client: AgentConfig(client=client, model="gpt-6-luna", modell="x"),
        lambda client: AgentConfig(client=client),
        lambda client: AgentConfig.model_validate({"client": client, "model": "gpt-6-luna", "modell": "x"}),
        lambda client: SearchToolConfig(modell="x"),
    ],
    ids=["unknown-option", "no-model", "model_validate", "tool-config"],
)
def test_warning_points_at_the_callers_file(client, build):
    with pytest.warns(FutureWarning) as caught:
        build(client)

    assert [warning.filename for warning in caught] == [__file__]


@pytest.mark.parametrize("extra", ["allow", "forbid", "ignore"])
def test_config_that_says_what_to_do_with_extras_is_left_to_do_it(extra):
    class OwnConfig(BaseToolConfig):
        model_config = ConfigDict(extra=extra)

    def build():
        if extra == "forbid":
            with pytest.raises(ValueError, match="Extra inputs are not permitted"):
                OwnConfig(colour="red")
        else:
            OwnConfig(colour="red")

    assert messages_from(build) == []


class AliasedConfig(BaseToolConfig):
    """Every way of giving an option another name."""

    model_config = ConfigDict(populate_by_name=True)

    api_key: str = Field(default="", validation_alias=AliasChoices("apiKey", "API_KEY", AliasPath("auth", "key")))
    base_url: str = Field(default="", alias="baseUrl")


@pytest.mark.parametrize(
    "options",
    [
        {"apiKey": "a"},
        {"API_KEY": "a"},
        {"auth": {"key": "a"}},
        {"api_key": "a"},
        {"baseUrl": "u"},
        {"base_url": "u"},
    ],
)
def test_aliases_are_known_options(options):
    assert messages_from(lambda: AliasedConfig(**options)) == []


def test_misspelled_alias_names_the_alias():
    messages = messages_from(lambda: AliasedConfig(baseUrI="u"))

    assert messages == [
        "AliasedConfig has no option 'baseUrI', so it's ignored. Did you mean 'baseUrl'? This becomes an error in 3.0."
    ]


def test_own_before_validator_that_renames_an_old_option_is_quiet(client):
    class RenamingConfig(AgentConfig):
        @model_validator(mode="before")
        @classmethod
        def rename_llm(cls, data):
            if "llm" in data:
                data["model"] = data.pop("llm")
            return data

    def build():
        assert RenamingConfig(client=client, llm="gpt-6-luna").model == "gpt-6-luna"

    assert messages_from(build) == []


class Holder(BaseModel):
    """A config inside another model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent: AgentConfig
    tool: Optional[SearchToolConfig] = None


@pytest.mark.parametrize("model", [{"model": "gpt-6-luna"}, {}], ids=["named", "left-out"])
def test_validating_a_config_again_warns_about_nothing(client, model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        agent_config = AgentConfig(client=client, **model)
    tool_config = SearchToolConfig(title="Search")

    def build():
        agent_config.model_copy(update={"name": "copy"})
        AgentConfig.model_validate(agent_config)
        AgentConfig.model_validate(agent_config.model_dump())
        SearchToolConfig.model_validate(tool_config.model_dump())
        Holder(agent=agent_config, tool=tool_config)

    assert messages_from(build) == []


class CalculatorToolConfig(BaseToolConfig):
    """Another tool's config, to choose from."""

    precision: int = 2


class ToolSettings(BaseModel):
    """Settings that take one of two configs."""

    tool: SearchToolConfig | CalculatorToolConfig


@pytest.mark.skipif(
    tuple(map(int, pydantic.VERSION.split(".")[:2])) < (2, 12),
    reason="Pydantic doesn't tell yet that a config is inside another model",
)
def test_config_that_is_chosen_by_its_options_warns_about_nothing():
    def build():
        assert ToolSettings(tool={"precision": 3}).tool == CalculatorToolConfig(precision=3)

    assert messages_from(build) == []


def test_config_without_a_model_says_which_one_is_used(client):
    messages = messages_from(lambda: AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](AgentConfig(client=client)))

    assert messages == [
        "AgentConfig got no model, so gpt-5.6-terra is used. In 3.0 you have to name one. To keep this one, write "
        "model='gpt-5.6-terra', and with an OpenAI client made without mode= also "
        "model_api_parameters={'reasoning_effort': 'none'}."
    ]


def test_config_with_its_own_default_model_is_quiet(client):
    class TeamConfig(AgentConfig):
        model: str = "gpt-6-luna"

    assert messages_from(lambda: TeamConfig(client=client)) == []
