import pytest

from atomic_agents import BaseIOSchema


def test_a_schema_without_a_docstring_shows_the_lines_to_write():
    with pytest.raises(ValueError) as raised:

        class Answer(BaseIOSchema):
            text: str

    assert str(raised.value) == (
        "Answer must have a non-empty docstring to serve as its description. The model reads it to know what this schema is "
        "for. Put one under the class line:\n\n"
        "    class Answer(BaseIOSchema):\n"
        '        """What this holds, in one sentence."""'
    )


def test_a_schema_built_on_another_schema_is_shown_with_that_base():
    class Answer(BaseIOSchema):
        """An answer."""

    with pytest.raises(ValueError) as raised:

        class Sourced(Answer):
            source: str

    assert "    class Sourced(Answer):\n" in str(raised.value)


def test_a_mixin_in_front_is_not_shown_as_the_base():
    class Shouting:
        pass

    with pytest.raises(ValueError) as raised:

        class Answer(Shouting, BaseIOSchema):
            text: str

    assert "    class Answer(BaseIOSchema):\n" in str(raised.value)
