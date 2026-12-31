"""The base of every config, which says so when it gets an option it doesn't know."""

from collections import Counter
from collections.abc import Mapping
from difflib import get_close_matches
from typing import ClassVar

from pydantic import AliasChoices, AliasPath, BaseModel, ValidationInfo, model_validator

from atomic_agents.base._caller_warning import warn_caller

_PROVIDER_SETTINGS = frozenset(
    {
        "frequency_penalty",
        "max_completion_tokens",
        "max_output_tokens",
        "max_retries",
        "max_tokens",
        "presence_penalty",
        "reasoning",
        "reasoning_effort",
        "seed",
        "stop",
        "stop_sequences",
        "strict",
        "temperature",
        "thinking",
        "timeout",
        "top_k",
        "top_p",
    }
)


class CheckedConfig(BaseModel):
    """
    A config that warns about an option it doesn't know, and ignores it as before.

    A subclass that sets `extra` in its `model_config` has said what happens to such an option, so it gets no warning.
    Neither does a config inside another model: with a union Pydantic tries each one, and the options pick which it is.
    A config that hands settings on to a provider names the option that takes them in `_provider_settings_option`.
    """

    _provider_settings_option: ClassVar[str | None] = None

    @model_validator(mode="before")
    @classmethod
    def _warn_about_unknown_options(cls, data: object, info: ValidationInfo) -> object:
        inside_another_model = info.field_name is not None
        if isinstance(data, Mapping) and cls.model_config.get("extra") is None and not inside_another_model:
            known = _option_names(cls)
            for name in data:
                if name not in known:
                    advice = _advice(str(name), known, cls._provider_settings_option)
                    warn_caller(
                        f"{cls.__name__} has no option '{name}', so it's ignored.{advice} This becomes an error in 3.0."
                    )
        return data


def _option_names(config: type[BaseModel]) -> set[str]:
    """Every name Pydantic can read an option of this config from."""
    names = set(config.model_fields)
    for field in config.model_fields.values():
        alias = field.validation_alias
        for choice in alias.choices if isinstance(alias, AliasChoices) else [alias]:
            if isinstance(choice, AliasPath):
                names.add(str(choice.path[0]))
            elif choice is not None:
                names.add(choice)
    return names


def _advice(unknown: str, options: set[str], provider_settings_option: str | None) -> str:
    candidates = options | _PROVIDER_SETTINGS if provider_settings_option else options
    meant = _closest(unknown, sorted(candidates))
    if meant is None:
        return ""
    advice = f" Did you mean '{meant}'?" if meant != unknown else ""
    if meant not in options:
        advice += f" Pass {provider_settings_option}={{'{meant}': ...}} instead."
    return advice


def _closest(unknown: str, candidates: list[str]) -> str | None:
    # difflib rates "modle" closer to "mode" than to "model", and "system_prompt" closer to "system_role" than to
    # "system_prompt_generator", so swapped letters and a name cut short are tried first.
    swapped = [candidate for candidate in candidates if Counter(candidate) == Counter(unknown)]
    cut_short = [candidate for candidate in candidates if candidate.startswith(f"{unknown}_")]
    return next(iter(swapped or cut_short or get_close_matches(unknown, candidates, n=1)), None)
