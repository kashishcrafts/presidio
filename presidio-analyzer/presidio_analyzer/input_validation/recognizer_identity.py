"""Recognizer names, and the check that configured recognizers can be told apart.

A recognizer is identified by its name and language: the name appears in every
result it returns. A registry entry that selects its class with ``class_name``
and sets no ``name`` gets one derived from the class and, for a recognizer that
runs a model, the model. The loader records how each recognizer of a predefined
entry got its name (see ``EntityRecognizer.name_source``), so that the registry
can require a name of its own on each recognizer that runs the same model as
another one.
"""

import inspect
import logging
import warnings
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .recognizer_configuration import constructor_parameters, nullable_settings

logger = logging.getLogger("presidio-analyzer")

#: The values of ``EntityRecognizer.name_source``.
GIVEN_NAME = "given"
DERIVED_NAME = "derived"
DEFAULT_NAME = "default"


def model_identity(recognizer_cls: type, settings: Mapping[str, Any]) -> Optional[str]:
    """Return the model that a registry entry runs, without loading it.

    It's the entry's ``model_name``, or the constructor's default when the
    entry doesn't set one. A ``null`` reaches the constructor, and so means no
    model, only where the parameter accepts None, as the registry applies it.

    :param recognizer_cls: The recognizer class of the entry.
    :param settings: The entry's settings.
    :return: The model, or None if the class takes no ``model_name`` or neither
        the entry nor the constructor names a model.
    """
    parameter = constructor_parameters(recognizer_cls).get("model_name")
    if parameter is None:
        return None
    model = settings.get("model_name")
    explicit_null = "model_name" in settings and model is None
    if explicit_null and "model_name" in nullable_settings(recognizer_cls):
        return None
    if model is None and parameter.default is not inspect.Parameter.empty:
        model = parameter.default
    return model if isinstance(model, str) and model.strip() else None


def derived_name(recognizer_cls: type, settings: Mapping[str, Any]) -> str:
    """Return the name of a registry entry that selects its class and has no name.

    It's the class name, followed by the model for a class that takes
    ``model_name``, as in ``GLiNERRecognizer:urchade/gliner_multi_pii-v1``. The
    model is kept as configured, so different models always get different
    names.

    :param recognizer_cls: The recognizer class of the entry.
    :param settings: The entry's settings.
    :return: The name.
    """
    model = model_identity(recognizer_cls, settings)
    return f"{recognizer_cls.__name__}:{model}" if model else recognizer_cls.__name__


def check_recognizer_identities(
    recognizers: Iterable[Any], strict: bool = False
) -> None:
    """Report recognizers that can't be told apart by their name and language.

    A recognizer needs a name that isn't empty, and two recognizers can't
    share a name in one language. Recognizers of one class that run the same
    model (their ``model_name``) in one language each need a name of their own:
    one their entry set with ``class_name``, rather than one derived from the
    class and the model, or the class name that selects the class. Names and
    languages that aren't text aren't compared.

    :param recognizers: The recognizers a configuration loaded.
    :param strict: Whether to raise instead of warning.
    :raises ValueError: If ``strict`` is True and some recognizers can't be
        told apart.
    """
    problems = []
    by_name: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    by_model: Dict[Tuple[type, str, str], List[Any]] = defaultdict(list)
    for recognizer in recognizers:
        name = getattr(recognizer, "name", None)
        language = getattr(recognizer, "supported_language", None)
        if not isinstance(name, str) or not isinstance(language, str):
            continue
        if not name.strip():
            problems.append(
                f"A recognizer of {type(recognizer).__name__} has an empty name."
            )
            continue
        by_name[(name, language)].append(recognizer)
        model = getattr(recognizer, "model_name", None)
        if isinstance(model, str) and model.strip():
            by_model[(type(recognizer), model, language)].append(recognizer)

    for (name, _), group in by_name.items():
        if len(group) < 2:
            continue
        if any(_source(r) == DERIVED_NAME and name != type(r).__name__ for r in group):
            # A name derived with a model holds it; a message doesn't repeat it.
            classes = sorted({type(r).__name__ for r in group})
            problems.append(
                f"{len(group)} recognizers ({', '.join(classes)}) share a name "
                "derived from their class and model in one language."
            )
        else:
            problems.append(
                f"{len(group)} recognizers are named '{name}' in one language."
            )
    for (recognizer_cls, _, _), group in by_model.items():
        if (
            len(group) < 2
            or all(_source(r) not in (DERIVED_NAME, DEFAULT_NAME) for r in group)
            # Reported above: they share a name.
            or len({r.name for r in group}) == 1
        ):
            continue
        problems.append(
            f"{len(group)} {recognizer_cls.__name__} recognizers run the same model "
            "in one language, and not every one of them has a name of its own."
        )
    # The same problem in several languages is reported once.
    report_identity_problems(list(dict.fromkeys(problems)), strict)


def _source(recognizer: Any) -> Optional[str]:
    return getattr(recognizer, "name_source", None)


def report_identity_problems(problems: List[str], strict: bool) -> None:
    """Raise or warn about recognizers that can't be told apart.

    It's the one place that decides: a registry configuration with
    ``strict: true`` raises, and otherwise a deprecation warning names the
    problems, until the next major release raises. Messages don't repeat
    configured values other than names.

    :param problems: The problems, one sentence each. Nothing is reported for
        an empty list.
    :param strict: Whether to raise instead of warning.
    :raises ValueError: If ``strict`` is True and there are problems.
    """
    if not problems:
        return
    message = (
        "Recognizers are identified by their name and language: "
        + " ".join(problems)
        + " Give each recognizer its own name, and list each language once."
    )
    if strict:
        raise ValueError(message)
    message += (
        " This will be rejected in the next major release; set strict: true in "
        "the registry configuration to reject it now."
    )
    warnings.warn(message, DeprecationWarning, stacklevel=3)
    logger.warning(message)
