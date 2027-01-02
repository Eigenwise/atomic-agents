"""Warn about somebody's code, on their own line."""

import asyncio
import os
import warnings

import pydantic


def _folder_of(package_file: str) -> str:
    # Not through Path: that rewrites the slashes, and Python compares this with the file name as it was imported.
    return os.path.dirname(package_file) + os.sep


# Pydantic sits between a user's line and our validators, and asyncio between it and a coroutine it runs.
_NOT_THE_CALLERS_CODE = (
    _folder_of(os.path.dirname(__file__)),
    _folder_of(pydantic.__file__),
    _folder_of(asyncio.__file__),
)


def warn_caller(message: str) -> None:
    """Give a FutureWarning on the line that called into the framework."""
    warnings.warn(message, FutureWarning, skip_file_prefixes=_NOT_THE_CALLERS_CODE)
