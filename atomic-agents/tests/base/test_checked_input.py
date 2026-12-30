"""The cases of the input check that the run methods of an agent don't show."""

import pytest
from pydantic import Field

from atomic_agents import BaseIOSchema
from atomic_agents.base._checked_input import checked_input


class Question(BaseIOSchema):
    """A question from a customer."""

    customer_name: str = Field(..., alias="customerName", description="Who asks.")


class Invoice(BaseIOSchema):
    """An invoice."""

    number: int = Field(..., description="The invoice number.")


@pytest.mark.parametrize("key", ["customer_name", "customerName"])
def test_a_dict_may_use_the_field_name_or_its_alias(key: str) -> None:
    assert checked_input({key: "Ada"}, Question).customer_name == "Ada"


def test_the_warning_points_at_the_line_outside_the_framework() -> None:
    with pytest.warns(FutureWarning) as caught:
        checked_input(Invoice(number=7), Question)

    assert caught[0].filename == __file__


@pytest.mark.parametrize("schema", [Question | Invoice, BaseIOSchema])
def test_a_declared_input_without_fields_of_its_own_takes_schemas_only(schema: type[BaseIOSchema]) -> None:
    invoice = Invoice(number=7)

    assert checked_input(invoice, schema) is invoice
    with pytest.raises(TypeError, match="Got dict. Pass an instance of a schema"):
        checked_input({"number": 7}, schema)
