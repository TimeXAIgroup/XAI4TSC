"""Low-level utilities: ``dict_to_args`` and ``rescale_array``."""

import inspect
import re
from types import FunctionType
from typing import get_args

import numpy as np


def dict_to_args(dict_to_filter: dict, func: FunctionType) -> dict:
    """
    Filter a dictionary to only contain arguments specified in func.

    Supported arguments are POSITIONAL_OR_KEYWORD, KEYWORD_ONLY,
    and VAR_KEYWORDS (in which case all arguments remain in the dict).
    Positional arguments without keyword (such as ``*args``) are not supported.

    Parameters
    ----------
    dict_to_filter : dict
        Dictionary to filter.
    func : FunctionType
        Function whose arguments will be kept.

    Returns
    -------
    dict
        Filtered dictionary containing only arguments of func.
    """
    if dict_to_filter is None:
        return None

    sig = inspect.signature(func)

    has_kwargs = any(
        param.kind == param.VAR_KEYWORD for param in sig.parameters.values()
    )
    if has_kwargs:
        return dict_to_filter

    filter_keys = [
        param.name
        for param in sig.parameters.values()
        if param.kind == param.POSITIONAL_OR_KEYWORD or param.kind == param.KEYWORD_ONLY
    ]
    filtered_dict = {
        filter_key: dict_to_filter[filter_key]
        for filter_key in filter_keys
        if filter_key in dict_to_filter
    }
    return filtered_dict


def rescale_array(
    array: np.ndarray, new_min: float = 0.0, new_max: float = 1.0
) -> np.ndarray:
    """Min-max rescale array values to [new_min, new_max]."""
    a_min, a_max = array.min(), array.max()
    if a_min == a_max:
        return np.full_like(array, new_min, dtype=float)
    return (array - a_min) / (a_max - a_min) * (new_max - new_min) + new_min


def _filename_slug(name: object, fallback: str) -> str:
    """
    Reduce a class name to something safe to put in a filename.

    A generated class name - an integer index, or a multi-hot row joined with
    dashes - is usable as-is, but a name supplied through an encoder's
    ``classes`` argument is arbitrary text: a ``/`` would silently write into a
    subdirectory or fail, and a space makes the path awkward to pass around.

    Parameters
    ----------
    name : object
        The display name, of any type; it is stringified first.
    fallback : str
        Used when *name* has no usable characters at all.

    Returns
    -------
    str
        *name* with every character outside ``[A-Za-z0-9._-]`` replaced by an
        underscore, runs collapsed and the ends trimmed.
    """
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")
    return slug or fallback


def _check_option[T](name: str, value: T, options: object, hint: str = "") -> T:
    """
    Validate an enum-like option, returning it unchanged.

    Called from constructors, so a typo fails when the object is built rather
    than when the option is first read.

    Parameters
    ----------
    name : str
        Parameter name, used in the error message.
    value : T
        The value given.
    options : object
        The ``Literal[...]`` type listing the allowed values.
    hint : str, optional
        Advice appended to the error message, e.g. when to pick which value.

    Returns
    -------
    T
        *value*.

    Raises
    ------
    ValueError
        If *value* is not one of the allowed values.
    """
    allowed = get_args(options)
    if value not in allowed:
        message = f"{name} must be one of {list(allowed)}, got {value!r}."
        raise ValueError(f"{message} {hint}" if hint else message)
    return value


def _accepts_named(func: object, name: str) -> bool:
    """
    Check whether *func* declares *name* as a real parameter.

    A ``**kwargs`` catch-all does not count. Quantus metrics declare one and then
    reject anything they do not name, so :func:`~xai4tsc.utils.utils.dict_to_args`
    cannot be used to decide what is safe to pass them - it keeps every key when the
    target has ``**kwargs``. This distinguishes "takes it" from "will raise on it".

    Parameters
    ----------
    func : object
        Callable to inspect.
    name : str
        Parameter name to look for.

    Returns
    -------
    bool
        ``True`` if *func* names *name* as a positional-or-keyword or keyword-only
        parameter.
    """
    try:
        param = inspect.signature(func).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
