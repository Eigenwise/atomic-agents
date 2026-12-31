from abc import ABC, abstractmethod
from typing import Dict, List, Optional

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
        self.background = (
            list(background) if background else ["This is a conversation with a helpful and friendly AI assistant."]
        )
        self.steps = list(steps) if steps else []
        self.output_instructions = list(output_instructions) if output_instructions else []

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
                prompt_parts.extend(f"- {item}" for item in content)
                prompt_parts.append("")

        if self.context_providers:
            prompt_parts.append(_written_out(self.context_providers) or _CONTEXT_HEADING)

        return "\n".join(prompt_parts).strip()
