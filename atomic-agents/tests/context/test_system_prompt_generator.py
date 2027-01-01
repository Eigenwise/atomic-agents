from typing import Dict, Optional

import pytest

from atomic_agents.context import (
    SystemPromptGenerator,
    BaseDynamicContextProvider,
    BaseSystemPromptGenerator,
)


class MockContextProvider(BaseDynamicContextProvider):
    def __init__(self, title: str, info: str):
        super().__init__(title)
        self._info = info

    def get_info(self) -> str:
        return self._info


class MockSystemPromptGenerator(BaseSystemPromptGenerator):
    def __init__(self, system_prompt: str, context_providers: Optional[Dict[str, BaseDynamicContextProvider]] = None):
        super().__init__(context_providers)
        self.system_prompt = system_prompt

    def generate_prompt(self):
        return self.system_prompt


def test_system_prompt_generator_default_initialization():
    generator = SystemPromptGenerator()
    assert generator.background == ["This is a conversation with a helpful and friendly AI assistant."]
    assert generator.steps == []
    assert generator.output_instructions == [
        "Always respond using the proper JSON schema.",
        "Always use the available additional information and context to enhance the response.",
    ]
    assert generator.context_providers == {}


def test_the_context_by_itself_is_what_the_prompt_ends_with():
    providers = {
        "first": MockContextProvider("First", "One"),
        "silent": MockContextProvider("Silent", ""),
        "second": MockContextProvider("Second", "Two\n"),
    }
    generator = SystemPromptGenerator(context_providers=providers)

    context = generator.generate_context()

    assert context == "# EXTRA INFORMATION AND CONTEXT\n## First\nOne\n\n## Second\nTwo"
    assert generator.generate_prompt().endswith(f"\n\n{context}")


@pytest.mark.parametrize("providers", [{}, {"silent": MockContextProvider("Silent", "")}])
def test_the_context_by_itself_is_empty_when_no_provider_has_something_to_say(providers):
    assert SystemPromptGenerator(context_providers=providers).generate_context() == ""


def test_system_prompt_generator_custom_initialization():
    background = ["Custom background"]
    steps = ["Step 1", "Step 2"]
    output_instructions = ["Custom instruction"]
    context_providers = {
        "provider1": MockContextProvider("Provider 1", "Info 1"),
        "provider2": MockContextProvider("Provider 2", "Info 2"),
    }

    generator = SystemPromptGenerator(
        background=background, steps=steps, output_instructions=output_instructions, context_providers=context_providers
    )

    assert generator.background == background
    assert generator.steps == steps
    assert generator.output_instructions == [
        "Custom instruction",
        "Always respond using the proper JSON schema.",
        "Always use the available additional information and context to enhance the response.",
    ]
    assert generator.context_providers == context_providers


def test_generate_prompt_without_context_providers():
    generator = SystemPromptGenerator(
        background=["Background info"], steps=["Step 1", "Step 2"], output_instructions=["Custom instruction"]
    )

    expected_prompt = """# IDENTITY and PURPOSE
- Background info

# INTERNAL ASSISTANT STEPS
- Step 1
- Step 2

# OUTPUT INSTRUCTIONS
- Custom instruction
- Always respond using the proper JSON schema.
- Always use the available additional information and context to enhance the response."""

    assert generator.generate_prompt() == expected_prompt


def test_generate_prompt_with_context_providers():
    generator = SystemPromptGenerator(
        background=["Background info"],
        steps=["Step 1"],
        output_instructions=["Custom instruction"],
        context_providers={
            "provider1": MockContextProvider("Provider 1", "Info 1"),
            "provider2": MockContextProvider("Provider 2", "Info 2"),
        },
    )

    expected_prompt = """# IDENTITY and PURPOSE
- Background info

# INTERNAL ASSISTANT STEPS
- Step 1

# OUTPUT INSTRUCTIONS
- Custom instruction
- Always respond using the proper JSON schema.
- Always use the available additional information and context to enhance the response.

# EXTRA INFORMATION AND CONTEXT
## Provider 1
Info 1

## Provider 2
Info 2"""

    assert generator.generate_prompt() == expected_prompt


def test_generate_prompt_with_empty_sections():
    generator = SystemPromptGenerator(background=[], steps=[], output_instructions=[])

    expected_prompt = """# IDENTITY and PURPOSE
- This is a conversation with a helpful and friendly AI assistant.

# OUTPUT INSTRUCTIONS
- Always respond using the proper JSON schema.
- Always use the available additional information and context to enhance the response."""

    assert generator.generate_prompt() == expected_prompt


def test_context_provider_repr():
    provider = MockContextProvider("Test Provider", "Test Info")
    assert repr(provider) == "Test Info"


def test_generate_prompt_with_empty_context_provider():
    empty_provider = MockContextProvider("Empty Provider", "")
    generator = SystemPromptGenerator(background=["Background"], context_providers={"empty": empty_provider})

    expected_prompt = """# IDENTITY and PURPOSE
- Background

# OUTPUT INSTRUCTIONS
- Always respond using the proper JSON schema.
- Always use the available additional information and context to enhance the response.

# EXTRA INFORMATION AND CONTEXT"""

    assert generator.generate_prompt() == expected_prompt


def test_base_system_prompt_generator_repr():
    mock_context_provider = MockContextProvider("Mock Provider", "Test")
    mock_generator = MockSystemPromptGenerator(
        context_providers={"mock_provider": mock_context_provider}, system_prompt="Test prompt"
    )

    assert repr(mock_generator) == "MockSystemPromptGenerator (providers=['mock_provider'])"


def test_custom_system_prompt_generator():
    mock_context_provider = MockContextProvider("Mock Provider", "Test")
    mock_generator = MockSystemPromptGenerator(
        context_providers={"mock_provider": mock_context_provider}, system_prompt="Test prompt"
    )

    assert mock_generator.context_providers == {"mock_provider": mock_context_provider}
    assert mock_generator.system_prompt == "Test prompt"


def test_system_prompt_generator_with_no_generate_prompt():
    with pytest.raises(TypeError):
        BaseSystemPromptGenerator()


def test_base_system_prompt_generator_with_no_context_providers():
    generator = MockSystemPromptGenerator(system_prompt="Test prompt")
    assert generator.context_providers == {}
    assert repr(generator) == "MockSystemPromptGenerator (providers=[])"


def test_provider_registered_on_one_generator_stays_out_of_another():
    context_providers = {"provider1": MockContextProvider("Provider 1", "Info 1")}
    generator = SystemPromptGenerator(context_providers=context_providers)
    other = SystemPromptGenerator(context_providers=context_providers)

    generator.context_providers["provider2"] = MockContextProvider("Provider 2", "Info 2")

    assert list(context_providers) == ["provider1"]
    assert "Provider 2" not in other.generate_prompt()


def test_lines_added_to_the_callers_lists_reach_the_prompt():
    background, steps = ["Custom background"], ["Step 1"]
    generator = SystemPromptGenerator(background=background, steps=steps)

    background.append("Background added later")
    steps.append("Step added later")

    prompt = generator.generate_prompt()
    assert "Background added later" in prompt
    assert "Step added later" in prompt
