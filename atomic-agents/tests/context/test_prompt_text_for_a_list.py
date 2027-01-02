import warnings

import pytest

from atomic_agents.context import SystemPromptGenerator

OPTIONS = ["background", "steps", "output_instructions"]


def future_warnings_of(**options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        generator = SystemPromptGenerator(**options)
    return generator, [warning for warning in caught if issubclass(warning.category, FutureWarning)]


@pytest.mark.parametrize("option", OPTIONS)
def test_one_text_is_one_line_and_says_the_line_to_write(option):
    generator, (warning,) = future_warnings_of(**{option: "You are nice."})

    assert str(warning.message) == (
        f"{option} is a list of lines, not one text, so it's used as one line. Write {option}=['You are nice.']. "
        "This becomes an error in 3.0."
    )
    assert warning.filename == __file__
    assert "- You are nice.\n" in f"{generator.generate_prompt()}\n"


@pytest.mark.parametrize(
    ("text", "start"),
    [
        (
            "\n    You are a very patient\n    assistant who explains everything. " * 5,
            "You are a very patient assistant who explains everything. Yo",
        ),
        ("你是一位非常有耐心的助手。" * 10, ("你是一位非常有耐心的助手。" * 10)[:60]),
    ],
    ids=["over lines", "without spaces"],
)
def test_a_long_text_is_cut_short_in_the_line_to_write(text, start):
    _, (warning,) = future_warnings_of(background=text)

    assert f"Write background=['{start}...']." in str(warning.message)


@pytest.mark.parametrize("value", [None, "", [], ["You are nice."], ("You are nice.",)])
def test_a_list_or_nothing_is_quiet(value):
    _, caught = future_warnings_of(**dict.fromkeys(OPTIONS, value))

    assert caught == []


def test_a_subclass_that_glues_its_own_prompt_keeps_working():
    class Glued(SystemPromptGenerator):
        def generate_prompt(self):
            return "PRE " + self.background + self.steps

    with pytest.warns(FutureWarning):
        generator = Glued(background="You are nice.", steps="Be brief.")

    assert generator.generate_prompt() == "PRE You are nice.Be brief."


def test_a_text_set_afterwards_is_one_line_too():
    generator = SystemPromptGenerator()
    generator.background = "You are nice."

    assert "- You are nice.\n" in generator.generate_prompt()
