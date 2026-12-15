"""Cassette digest number formatting beyond what the TCK vectors can express."""

from __future__ import annotations

import pytest

from descoped_llm_client import LlmProviderError
from descoped_llm_client.cassette import _jcs_number
from descoped_llm_client.error import InternalErrorDetail


def test_jcs_refuses_an_integer_beyond_double_range() -> None:
    with pytest.raises(LlmProviderError) as info:
        _jcs_number(10**400)
    assert isinstance(info.value.detail, InternalErrorDetail)
