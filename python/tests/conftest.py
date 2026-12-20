"""Fixtures shared by the Python tests."""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType

import pytest

FrameLocalsHolding = Callable[[BaseException, str, str], list[tuple[str, str]]]


def _frame_locals_holding(
    error: BaseException, secret: str, own_file: str
) -> list[tuple[str, str]]:
    """Every (function, local) of a frame on the error's traceback, or on the traceback of an
    error in its chain, whose repr holds ``secret``. The frames of ``own_file``, the test that
    asks, are left out: its locals hold what its server captured."""
    found: list[tuple[str, str]] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        tb: TracebackType | None = current.__traceback__
        while tb is not None:
            frame = tb.tb_frame
            if frame.f_code.co_filename != own_file:
                for name, value in frame.f_locals.items():
                    if secret in repr(value):
                        found.append((frame.f_code.co_name, name))
            tb = tb.tb_next
        current = current.__cause__ or current.__context__
    return found


@pytest.fixture
def frame_locals_holding() -> FrameLocalsHolding:
    return _frame_locals_holding
