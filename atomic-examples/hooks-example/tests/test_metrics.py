from types import SimpleNamespace

from hooks_example import main


def test_a_response_that_does_not_parse_counts_as_failed_only():
    counts = {name: main.metrics[name] for name in ("successful_requests", "failed_requests")}
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)

    main.on_completion_response(SimpleNamespace(usage=usage))
    main.on_parse_error(ValueError("doesn't fit the schema"))

    assert main.metrics["successful_requests"] == counts["successful_requests"]
    assert main.metrics["failed_requests"] == counts["failed_requests"] + 1
