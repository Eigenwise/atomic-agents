"""Decision spans."""

from __future__ import annotations

import asyncio
import functools
import logging
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any, Awaitable, Callable, Coroutine, Iterator

from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from atomic_agents.agents.atomic_decision import AtomicDecision, _read_result
from atomic_agents.base.base_io_schema import BaseIOSchema

from . import installation
from .tracing_config import TracingConfig
from .span_attributes import (
    ATTR_DECISION_ANSWERS,
    ATTR_INPUT_SCHEMA,
    ATTR_MODEL,
    ATTR_OI_MODEL_NAME,
    ATTR_OI_TOKEN_COUNT_COMPLETION,
    ATTR_OI_TOKEN_COUNT_PROMPT,
    ATTR_OI_TOKEN_COUNT_TOTAL,
    ATTR_OPERATION,
    ATTR_OUTPUT_SCHEMA,
    ATTR_PROVIDER_NAME,
    ATTR_REQUEST_MODEL,
    PROVIDER_NAMES,
    _best_effort_attributes,
    _optional_attributes,
    _suppressed,
    _without_none,
)
from .span_payloads import _record_failure, _record_payload, _set_output_safely, _set_run_input_safely


logger = logging.getLogger("atomic_agents.observability.tracing")


DecisionReply = tuple[BaseIOSchema, dict[str, Any]]


def _provider_name(decision: AtomicDecision) -> str:
    provider = decision.client._provider
    return PROVIDER_NAMES.get(provider, provider)


def _decision_start_attributes(decision: AtomicDecision) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {ATTR_OPERATION: "decide"}
    attributes.update(
        _best_effort_attributes(
            {
                ATTR_REQUEST_MODEL: lambda: decision.model,
                ATTR_MODEL: lambda: decision.model,
                ATTR_PROVIDER_NAME: lambda: _provider_name(decision),
                ATTR_INPUT_SCHEMA: lambda: decision.input_schema.__name__,
                ATTR_OUTPUT_SCHEMA: lambda: decision.output_schema.__name__,
            }
        )
    )
    attributes.update(_optional_attributes("LLM", _without_none({ATTR_OI_MODEL_NAME: attributes.get(ATTR_MODEL)})))
    return attributes


def _reported_count(usage: object, *path: str) -> int | None:
    for key in path:
        usage = usage.get(key) if isinstance(usage, dict) else None
    return usage if isinstance(usage, int) else None


def _usage_attributes(usage: object, config: TracingConfig) -> dict[str, AttributeValue]:
    prompt = _reported_count(usage, "input_tokens")
    completion = _reported_count(usage, "output_tokens")
    counts = {
        "gen_ai.usage.input_tokens": prompt,
        "gen_ai.usage.output_tokens": completion,
        "gen_ai.usage.cache_read.input_tokens": _reported_count(usage, "input_tokens_details", "cached_tokens"),
    }
    if config.openinference_attributes:
        counts[ATTR_OI_TOKEN_COUNT_PROMPT] = prompt
        counts[ATTR_OI_TOKEN_COUNT_COMPLETION] = completion
        counts[ATTR_OI_TOKEN_COUNT_TOTAL] = None if prompt is None or completion is None else prompt + completion
    return _without_none(counts)


def _record_answers(span: Span, output: BaseIOSchema, reply: dict[str, Any], config: TracingConfig) -> None:
    try:
        answers = {field_name: asdict(answer) for field_name, answer in _read_result(output, reply).answers.items()}
    except Exception as error:
        logger.debug("Could not collect tracing decision answers: %s", error)
        return
    _record_payload(span, ((ATTR_DECISION_ANSWERS, None),), answers, config.hide_outputs, config)


def _finish_decision_span(span: Span, decided: DecisionReply, config: TracingConfig) -> None:
    output, reply = decided
    _set_output_safely(span, output, config=config)
    _record_answers(span, output, reply, config)
    span.set_attributes(_usage_attributes(reply.get("usage"), config))
    span.set_status(Status(StatusCode.OK))


@contextmanager
def _decision_span(decision: AtomicDecision, user_input: BaseIOSchema) -> Iterator[tuple[Span, TracingConfig]]:
    installed = installation._current_installation()
    config = installed.config
    with installed.tracer.start_as_current_span(
        f"decide {decision.name or type(decision).__name__}",
        attributes=_decision_start_attributes(decision),
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        _set_run_input_safely(span, decision, user_input)
        try:
            yield span, config
        except asyncio.CancelledError:
            span.set_attribute("atomic_agents.cancelled", True)
            raise
        except BaseException as error:
            _record_failure(span, error, config)
            raise


def _trace_decision_call(
    wrapped: Callable[[AtomicDecision, BaseIOSchema], DecisionReply],
) -> Callable[[AtomicDecision, BaseIOSchema], DecisionReply]:
    @functools.wraps(wrapped)
    def traced(decision: AtomicDecision, user_input: BaseIOSchema) -> DecisionReply:
        if not installation.is_installed() or _suppressed():
            return wrapped(decision, user_input)
        with _decision_span(decision, user_input) as (span, config):
            decided = wrapped(decision, user_input)
            _finish_decision_span(span, decided, config)
            return decided

    return traced


def _trace_decision_async_call(
    wrapped: Callable[[AtomicDecision, BaseIOSchema], Awaitable[DecisionReply]],
) -> Callable[[AtomicDecision, BaseIOSchema], Coroutine[object, object, DecisionReply]]:
    @functools.wraps(wrapped)
    async def traced(decision: AtomicDecision, user_input: BaseIOSchema) -> DecisionReply:
        if not installation.is_installed() or _suppressed():
            return await wrapped(decision, user_input)
        with _decision_span(decision, user_input) as (span, config):
            decided = await wrapped(decision, user_input)
            _finish_decision_span(span, decided, config)
            return decided

    return traced


_DECISION_WRAPPERS = {
    "_decide": _trace_decision_call,
    "_decide_async": _trace_decision_async_call,
}
