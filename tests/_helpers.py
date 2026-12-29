"""Shared test helpers (tests/ is not a package; import as `from _helpers import ...`)."""

from __future__ import annotations

import asyncio
import functools


def sync(fn):
    """Run an async test body on a fresh loop -- plain pytest, no plugins."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


class NullOutput:
    """AudioOutput double: counts bytes instead of opening a device."""

    def __init__(self) -> None:
        self.written = 0
        self.closed = False

    def write(self, chunk: bytes) -> None:
        self.written += len(chunk)

    def close(self) -> None:
        self.closed = True
