"""Unit tests for src/xai4tsc/utils/utils.py."""

import pytest

from xai4tsc.utils import dict_to_args

# ── dict_to_args ──────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_dict_to_args_filters_unknown_keys():
    def fn(a, b):
        pass

    result = dict_to_args({"a": 1, "b": 2, "c": 3}, fn)
    assert result == {"a": 1, "b": 2}
    assert "c" not in result


@pytest.mark.unit
def test_dict_to_args_keeps_all_when_var_kwargs():
    def fn(**kwargs):
        pass

    d = {"x": 1, "y": 2, "z": 3}
    assert dict_to_args(d, fn) == d


@pytest.mark.unit
def test_dict_to_args_returns_none_when_none():
    def fn(a):
        pass

    assert dict_to_args(None, fn) is None


@pytest.mark.unit
def test_dict_to_args_keyword_only():
    def fn(a, *, b, c):
        pass

    result = dict_to_args({"a": 1, "b": 2, "c": 3, "d": 4}, fn)
    assert "a" in result
    assert "b" in result
    assert "c" in result
    assert "d" not in result
