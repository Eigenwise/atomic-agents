from abc import ABC, abstractmethod
from textwrap import shorten
from typing import Dict, List, Optional, Union

from atomic_agents.base._caller_warning import warn_caller


def _warn_about_one_text(option: str, value: Optional[List[str]]) -> None:
    if isinstance(value, str) and value:
        warn_caller(
            f"{option} is a list of lines, not one text, so it's used as one line. "
            f"Write {option}=[{shorten(value, 60)!r}]. This becomes an error in 3.0."
        )


def _as_lines(content: Union[str, List[str]]) -> List[str]:
    """Take one text given for a list of lines as that list, which would otherwise be split into its letters."""
    return [content] if isinstance(content, str) else content


class BaseDynamicContextProvider(ABC):
    def __init__(self, title: str):
        self.title = title

    @abstractmethod
    def get_info(self) -> str:
        pass

    def __repr__(self) -> str:
        return self.get_info()


class BaseSystemPromptGenerator(ABC):
    def __init__(self, context_providers: Optional[Dict[str, BaseDynamicContextProvider]] = None):
        self.context_providers = context_providers or {}

    @abstractmethod
    def generate_prompt(self) -> str:
        pass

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
            prompt_parts.append("# EXTRA INFORMATION AND CONTEXT")
            for provider in self.context_providers.values():
                info = provider.get_info()
                if info:
                    prompt_parts.append(f"## {provider.title}")
                    prompt_parts.append(info)
                    prompt_parts.append("")

        return "\n".join(prompt_parts).strip()
