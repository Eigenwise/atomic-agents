"""
Atomic Agents - A modular framework for building AI agents.
"""

# Core exports - base classes only
from .agents.atomic_agent import AtomicAgent, AgentConfig, BasicChatInputSchema, BasicChatOutputSchema
from .agents.atomic_decision import AtomicDecision, DecisionAnswer, DecisionConfig, DecisionResult
from .base import BaseIOSchema, BaseTool, BaseToolConfig, VideoURL

# Version info - read from pyproject.toml via package metadata
from importlib.metadata import version as _version

__version__ = _version("atomic-agents")

__all__ = [
    "AtomicAgent",
    "AgentConfig",
    "BasicChatInputSchema",
    "BasicChatOutputSchema",
    "AtomicDecision",
    "DecisionConfig",
    "DecisionAnswer",
    "DecisionResult",
    "BaseIOSchema",
    "BaseTool",
    "BaseToolConfig",
    "VideoURL",
]
