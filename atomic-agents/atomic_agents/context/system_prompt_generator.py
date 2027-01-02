from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union

from atomic_agents.base._caller_warning import warn_caller

_QUOTED_CHARACTERS = 60


def _start_of(text: str) -> str:
    on_one_line = " ".join(text.split())
    return on_one_line if len(on_one_line) <= _QUOTED_CHARACTERS else f"{on_one_line[:_QUOTED_CHARACTERS]}..."


def _warn_about_one_text(option: str, value: Optional[List[str]]) -> None:
    if isinstance(value, str) and value:
        warn_caller(
            f"{option} is a list of lines, not one text, so it's used as one line. "
            f"Write {option}=[{_start_of(value)!r}]. This becomes an error in 3.0."
        )


def _as_lines(content: Union[str, List[str]]) -> List[str]:
    """Take one text given for a list of lines as that list, which would otherwise be split into its letters."""
    return [content] if isinstance(content, str) else content


_CONTEXT_HEADING = "# EXTRA INFORMATION AND CONTEXT"


class BaseDynamicContextProvider(ABC):
    def __init__(self, title: str):
        self.title = title

    @abstractmethod
    def get_info(self) -> str:
        pass

    def __repr__(self) -> str:
        return self.get_info()


def _written_out(context_providers: Dict[str, BaseDynamicContextProvider]) -> str:
    """What the context providers have to say, under one heading, or "" when that's nothing."""
    parts = []
    for provider in context_providers.values():
        info = provider.get_info()
        if info:
            parts.extend([f"## {provider.title}", info, ""])
    return "\n".join([_CONTEXT_HEADING, *parts]).strip() if parts else ""


class BaseSystemPromptGenerator(ABC):
    def __init__(self, context_providers: Optional[Dict[str, BaseDynamicContextProvider]] = None):
        # Copy so registering/unregistering providers on one generator does
        # not mutate the caller's dict or leak into other generators built
        # from the same dict.
        self.context_providers = dict(context_providers) if context_providers else {}

    @abstractmethod
    def generate_prompt(self) -> str:
        pass

    def generate_context(self) -> str:
        """
        The context providers' text by itself, or "" when none has something to say.

        Only an agent with context_placement="newest_message" calls this. It sends the text with the newest user message, and
        calls generate_prompt() without context providers for the system prompt. Override it to give that text its own layout.
        """
        return _written_out(self.context_providers)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__} (providers={list(self.context_providers)})"


class SystemPromptGenerator(BaseSystemPromptGenerator):
    def __init__(
        self,
        background: Optional[List[str]] = None,
        steps: Optional[List[str]] = None,
        output_instructions: Optional[List[str]] = None,
        context_providers: Optional[Dict[str, BaseDynamicContextProvider]] = None,
    ):
        super().__init__(context_providers=context_providers)
        _warn_about_one_text("background", background)
        _warn_about_one_text("steps", steps)
        _warn_about_one_text("output_instructions", output_instructions)
        self.background = background or ["This is a conversation with a helpful and friendly AI assistant."]
        self.steps = steps or []
        self.output_instructions = list(_as_lines(output_instructions)) if output_instructions else []

        self.output_instructions.extend(
            [
                "Always respond using the proper JSON schema.",
                "Always use the available additional information and context to enhance the response.",
            ]
        )

    def generate_prompt(self) -> str:
        sections = [
            ("IDENTITY and PURPOSE", self.background),
            ("INTERNAL ASSISTANT STEPS", self.steps),
            ("OUTPUT INSTRUCTIONS", self.output_instructions),
        ]

        prompt_parts = []

        for title, content in sections:
            if content:
                prompt_parts.append(f"# {title}")
                prompt_parts.extend(f"- {line}" for line in _as_lines(content))
                prompt_parts.append("")

        if self.context_providers:
            prompt_parts.append(_written_out(self.context_providers) or _CONTEXT_HEADING)

        return "\n".join(prompt_parts).strip()
