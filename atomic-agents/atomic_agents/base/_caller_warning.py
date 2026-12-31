"""Warn about somebody's code, on their own line."""

from pathlib import Path
import warnings

import pydantic

# Pydantic sits between a user's line and our validators.
_NOT_THE_CALLERS_CODE = (str(Path(__file__).parents[1]), str(Path(pydantic.__file__).parent))


def warn_caller(message: str) -> None:
    """Give a FutureWarning on the line that called into the framework."""
    warnings.warn(message, FutureWarning, skip_file_prefixes=_NOT_THE_CALLERS_CODE)
