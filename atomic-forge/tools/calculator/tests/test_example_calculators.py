"""Exercise the copies of this calculator that ship inside the examples."""

import importlib.util
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
EXAMPLE_CALCULATORS = {
    "orchestration-agent": "atomic-examples/orchestration-agent/orchestration_agent/tools/calculator.py",
    "phoenix-tracing": "atomic-examples/phoenix-tracing/phoenix_tracing/tools/calculator.py",
}


@pytest.fixture(params=EXAMPLE_CALCULATORS.values(), ids=EXAMPLE_CALCULATORS.keys())
def calculator_module(request):
    spec = importlib.util.spec_from_file_location("example_calculator", REPOSITORY_ROOT / request.param)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_python_in_the_expression_is_not_run(calculator_module, tmp_path):
    written_by_expression = tmp_path / "written"
    expression = f"__import__('pathlib').Path({written_by_expression.as_posix()!r}).touch()"

    with pytest.raises(ValueError):
        calculator_module.CalculatorTool().run(calculator_module.CalculatorToolInputSchema(expression=expression))

    assert not written_by_expression.exists()


def test_the_examples_own_questions_still_calculate(calculator_module):
    result = calculator_module.CalculatorTool().run(
        calculator_module.CalculatorToolInputSchema(expression="sin(pi/3)**3 + 17 * 23")
    )

    assert float(result.result) == pytest.approx(391.649519, abs=1e-6)


@pytest.mark.parametrize("expression, expected", [("gcd(12, 18, 27)", 3), ("lcm(4, 6, 10)", 60)])
def test_gcd_and_lcm_take_three_operands(calculator_module, expression, expected):
    result = calculator_module.CalculatorTool().run(calculator_module.CalculatorToolInputSchema(expression=expression))

    assert float(result.result) == expected
