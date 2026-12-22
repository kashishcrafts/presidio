"""Registry entry settings derived from each recognizer's constructor.

A registry entry for a recognizer can set every keyword parameter of the
recognizer's constructor, and of the parent constructors it passes ``**kwargs``
on to, except parameters that take objects YAML can't build, such as a client.
Each setting is validated with its parameter's type annotation, as far as YAML
can express the type, so adding a parameter to a recognizer's constructor makes
it a setting with no change to the configuration layer. Registry keys, such as
``name`` and ``supported_languages``, keep their own validation.
"""

import collections.abc
import inspect
import logging
import re
import types
import typing
import warnings
from difflib import get_close_matches
from enum import Enum
from typing import (
    Annotated,
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    SerializerFunctionWrapHandler,
    StrictBool,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)

from presidio_analyzer import PatternRecognizer
from presidio_analyzer._model_options import REMOTE_CODE_OPTION, TYPO_CUTOFF
from presidio_analyzer.chunkers import BaseTextChunker

from .yaml_recognizer_models import (
    BaseRecognizerConfig,
    CustomRecognizerConfig,
    PredefinedRecognizerConfig,
    TextChunkerConfig,
    _reject_keys_that_are_not_text,
    forwards_entry_keys,
    legacy_entry_model,
)

logger = logging.getLogger("presidio-analyzer")

# A predefined entry can't set these, so its model leaves them out: the
# registry rejects them on an entry marked as predefined.
_CUSTOM_ONLY_KEYS = frozenset({"patterns", "deny_list"})
_ENTITY_KEYS = ("supported_entity", "supported_entities")
# Built into a text chunker from its settings by the registry, whatever the
# recognizer, as before settings were derived from constructors.
_TEXT_CHUNKER = "text_chunker"
# Checked by the loader against the class's COUNTRY_CODE, as configured, for
# the recognizers whose entries pass keys to their constructors.
_COUNTRY_CODE = "country_code"
# How much of an unknown key a message shows (see _key_label).
_KEY_LABEL_LENGTH = 40

_KEYWORD_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)
_SEQUENCES = (
    list,
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Collection,
    collections.abc.Iterable,
)
_SETS = (set, collections.abc.Set, collections.abc.MutableSet)
_MAPPINGS = (dict, collections.abc.Mapping, collections.abc.MutableMapping)
_SCALARS = (str, int, float, bool, type(None), list, dict, tuple, set, frozenset)

# Where each model is cached on its recognizer class, so it lives and goes away
# with the class.
_MODELS_ATTRIBUTE = "_derived_config_models"

_STUB_CODE = (lambda: None).__code__


def constructor_parameters(recognizer_cls: type) -> Dict[str, inspect.Parameter]:
    """Return the keyword parameters that a registry entry can set on a class.

    These are the parameters of the class's constructor and of the parent
    constructors that it passes ``**kwargs`` on to, up to the first one that
    takes no ``**kwargs`` or whose entries pass unknown keys to it (see
    forwards_entry_keys). A parameter that several of them declare counts as
    declared by the one closest to the class. A parameter that takes objects
    YAML can't build, such as a client, isn't a setting, and neither is one
    whose name pydantic reserves, such as ``model_config`` or one that starts
    with an underscore. ``text_chunker`` takes a chunker's settings.
    Annotations are resolved, keeping ``Annotated`` metadata.

    :param recognizer_cls: The recognizer class.
    :return: The parameters, by name.
    """
    parameters = {}
    for _, init, signature in _constructor_chain(recognizer_cls):
        hints = _type_hints(init)
        for name, parameter in signature.parameters.items():
            if name == "self" or name in parameters or not _can_be_a_field(name):
                continue
            annotation = hints.get(name, parameter.annotation)
            if _takes_objects(annotation) and name != _TEXT_CHUNKER:
                continue
            if parameter.kind in _KEYWORD_KINDS:
                parameters[name] = parameter.replace(annotation=annotation)
    return parameters


def nullable_settings(recognizer_cls: type) -> Set[str]:
    """Return the settings of a class that an entry can set to null.

    They're the constructor parameters (see :func:`constructor_parameters`)
    that accept None. A null for another setting keeps the constructor default.

    :param recognizer_cls: The recognizer class.
    :return: The names of the settings.
    """
    return {
        name
        for name, parameter in constructor_parameters(recognizer_cls).items()
        if _accepts_none(parameter)
    }


def derive_config_model(recognizer_cls: type) -> Type[PredefinedRecognizerConfig]:
    """Return the model that validates the predefined entries of a recognizer.

    Besides the registry keys, its fields are the recognizer's constructor
    parameters (see :func:`constructor_parameters`) other than ``patterns``
    and ``deny_list``, which only a custom entry can set. Each field has the
    parameter's default and the type of its annotation, with ``Any`` for the
    parts YAML can't express; ``text_chunker`` takes a chunker's settings.
    A parameter that defaults to None also accepts None. For a recognizer whose
    entries pass unknown keys to its constructor (see forwards_entry_keys), a
    setting that its former model didn't declare takes any value, as before.
    The recognizer's ``CONFIG_MODEL`` validators apply as well. The model is
    built once per class.

    :param recognizer_cls: The recognizer class.
    :return: A subclass of PredefinedRecognizerConfig for the class.
    :raises TypeError: If the class's CONFIG_MODEL isn't a pydantic model
        with validators only.
    """
    return _cached_model(recognizer_cls, PredefinedRecognizerConfig)


def custom_config_model() -> Type[CustomRecognizerConfig]:
    """Return the model that validates custom entries.

    A custom entry builds a PatternRecognizer, so its settings are that
    constructor's parameters, as for :func:`derive_config_model`.

    :return: A subclass of CustomRecognizerConfig.
    """
    return _cached_model(PatternRecognizer, CustomRecognizerConfig)


def validate_recognizer_entry(
    model: Type[BaseRecognizerConfig],
    entry: Mapping[str, Any],
    strict: bool,
    reject_set_unknown_keys: bool = False,
) -> BaseRecognizerConfig:
    """Validate a registry entry with the model derived for its recognizer.

    A key that is neither a registry key nor a setting is ignored with a
    warning, or, if the recognizer's entries pass such keys to its constructor
    (see forwards_entry_keys), kept unless it's null. A null setting whose
    parameter doesn't accept None keeps the constructor default, as before; a
    null one that accepts None is passed on as None. An invalid value for an
    optional setting that registry entries couldn't set before is ignored with a
    warning too, so the recognizer keeps its default. A strict registry rejects
    both instead. Other invalid values fail: those of registry keys and
    required settings, and rules that a recognizer's ``CONFIG_MODEL`` checks
    on the whole entry. Messages name keys, never their values.

    :param model: The model of the entry's recognizer, from
        :func:`derive_config_model` or :func:`custom_config_model`.
    :param entry: The entry as configured, with its type.
    :param strict: Whether the registry rejects unknown keys and invalid values
        instead of ignoring them with a warning.
    :param reject_set_unknown_keys: Whether to reject an enabled entry's unknown
        keys that aren't null, unless the recognizer's entries pass them to its
        constructor, which rejected them before.
    :return: The validated entry.
    :raises ValueError: If a key isn't text, if the entry has an unknown key
        or an invalid value that it can't ignore, or if the entry isn't valid
        for its model.
    """
    _reject_keys_that_are_not_text(entry)
    entry = dict(entry)
    unknown = sorted(set(entry) - set(model.model_fields))
    if unknown and strict:
        raise ValueError(_unknown_keys_message(model, entry, unknown))
    passes_through = model.model_config.get("extra") == "allow"
    if unknown and reject_set_unknown_keys and not passes_through and _enabled(entry):
        set_keys = [key for key in unknown if entry[key] is not None]
        if set_keys:
            raise ValueError(_unknown_keys_message(model, entry, set_keys))
    if unknown and not passes_through:
        _warn(
            f"{_unknown_keys_message(model, entry, unknown)} These keys are "
            "ignored. Unknown keys will be rejected in the next major release; "
            "set strict: true in the registry configuration to reject them now."
        )
    # A pass-through constructor gets the unknown keys, as before, except null ones.
    for key in unknown:
        if not passes_through or entry[key] is None:
            del entry[key]

    parameters = model.recognizer_parameters
    for name, parameter in parameters.items():
        if name in entry and entry[name] is None and not _accepts_none(parameter):
            del entry[name]

    try:
        return model.model_validate(entry)
    except ValidationError as error:
        ignored = None if strict else _ignorable_errors(model, error)
        if not ignored:
            raise
    _warn(
        f"{_entry_subject(model, entry)} has invalid values for {sorted(ignored)}, "
        "so these settings are ignored and the recognizer keeps its defaults: "
        + "; ".join(f"'{key}': {ignored[key].rstrip('.')}" for key in sorted(ignored))
        + ". Invalid values will be rejected in the next major release; set "
        "strict: true in the registry configuration to reject them now."
    )
    for key in ignored:
        del entry[key]
    return model.model_validate(entry)


def _ignorable_errors(
    model: Type[BaseRecognizerConfig], error: ValidationError
) -> Optional[Dict[str, str]]:
    """Return the message of each invalid setting, if the entry can ignore them all.

    These are optional settings that registry entries couldn't set before: the
    constructor settings of a recognizer whose entries didn't pass them on (see
    forwards_entry_keys), and ``country_code`` on a predefined entry. An error
    that the whole entry raises, such as a rule across settings, can't be
    ignored.
    """
    if forwards_entry_keys(model.recognizer_class):
        return None
    ignorable = {
        name
        for name, parameter in model.recognizer_parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    if issubclass(model, PredefinedRecognizerConfig):
        ignorable.add("country_code")
    messages: Dict[str, str] = {}
    for details in error.errors():
        location = details["loc"]
        if not location or location[0] not in ignorable:
            return None
        messages.setdefault(location[0], details["msg"].removeprefix("Value error, "))
    return messages


def _warn(message: str) -> None:
    """Warn about a configuration problem that a strict registry rejects."""
    warnings.warn(message, DeprecationWarning, stacklevel=3)
    logger.warning(message)


def _enabled(entry: Mapping[str, Any]) -> bool:
    """Return whether an entry as configured is enabled, as its model reads it.

    A value the model rejects counts as enabled; the model reports it.
    """
    try:
        return TypeAdapter(bool).validate_python(entry.get("enabled", True))
    except ValidationError:
        return True


def _cached_model(
    recognizer_cls: type, base: Type[BaseRecognizerConfig]
) -> Type[BaseRecognizerConfig]:
    """Return the model for the class and base, deriving it the first time."""
    models = recognizer_cls.__dict__.get(_MODELS_ATTRIBUTE)
    if models is None:
        models = {}
        setattr(recognizer_cls, _MODELS_ATTRIBUTE, models)
    if base not in models:
        models[base] = _derive_model(recognizer_cls, base)
    return models[base]


def _derive_model(
    recognizer_cls: type, base: Type[BaseRecognizerConfig]
) -> Type[BaseRecognizerConfig]:
    """Build the model of a recognizer's entries on a registry-key model."""
    rules = recognizer_cls.CONFIG_MODEL
    if rules is not None and not (
        isinstance(rules, type) and issubclass(rules, BaseModel)
    ):
        raise TypeError(
            f"{recognizer_cls.__name__}.CONFIG_MODEL must be a pydantic model class."
        )
    if rules is not None and rules.model_fields:
        raise TypeError(
            f"{recognizer_cls.__name__}.CONFIG_MODEL declares fields "
            f"{sorted(rules.model_fields)}. It holds validators only: the "
            "settings and their types come from the constructor."
        )

    excluded = set(base.model_fields)
    if base is PredefinedRecognizerConfig:
        # country_code is a registry key there, checked against COUNTRY_CODE.
        excluded |= _CUSTOM_ONLY_KEYS | {_COUNTRY_CODE}
    parameters = {
        name: parameter
        for name, parameter in constructor_parameters(recognizer_cls).items()
        if name not in excluded
    }
    annotations: Dict[str, Any] = {
        "recognizer_class": ClassVar[type],
        "recognizer_parameters": ClassVar[Mapping[str, inspect.Parameter]],
    }
    namespace: Dict[str, Any] = {
        "__module__": __name__,
        "__doc__": f"Registry entry of {recognizer_cls.__name__}.",
        "recognizer_class": recognizer_cls,
        "recognizer_parameters": types.MappingProxyType(parameters),
        # Keys the constructor takes in **kwargs stay on the entry.
        "model_config": ConfigDict(
            extra="allow" if forwards_entry_keys(recognizer_cls) else "forbid"
        ),
        # The model is built at run time, so pickle can't find it by name.
        "__reduce__": _reduce_entry,
        "validate_required_settings": model_validator(mode="after")(
            _check_required_settings
        ),
        "serialize_set_settings": model_serializer(mode="wrap")(
            _serialize_set_settings
        ),
    }
    if base is PredefinedRecognizerConfig:
        annotations[_COUNTRY_CODE] = (
            Any if forwards_entry_keys(recognizer_cls) else Optional[str]
        )
        namespace[_COUNTRY_CODE] = None
    if forwards_entry_keys(recognizer_cls):
        namespace["model_dump"] = _dump_without_none
    # A setting that the former model didn't declare reached the constructor as
    # configured, so it still takes any value.
    legacy = (
        legacy_entry_model(recognizer_cls)
        if base is PredefinedRecognizerConfig
        else None
    )
    for name, parameter in parameters.items():
        field_type = _yaml_type(parameter.annotation, name == _TEXT_CHUNKER)
        if legacy is not None and name not in legacy.model_fields:
            field_type = Any
        if name == REMOTE_CODE_OPTION:
            # Only a YAML boolean lets a model repository run code, whatever
            # the annotation (see _model_options).
            field_type = StrictBool
        if _accepts_none(parameter):
            field_type = Optional[field_type]
        annotations[name] = field_type
        namespace[name] = _yaml_default(parameter, field_type)
    namespace["__annotations__"] = annotations

    bases = (base,) if rules is None else (base, rules)
    return types.new_class(
        f"{recognizer_cls.__name__}Config",
        bases,
        exec_body=lambda class_namespace: class_namespace.update(namespace),
    )


def _serialize_set_settings(
    self: BaseRecognizerConfig, handler: SerializerFunctionWrapHandler
) -> Dict[str, Any]:
    """Dump an entry, a method of its model, without the settings it doesn't set.

    So a dumped entry that is loaded again keeps the constructor defaults, and
    the registry's regex flags, for the settings it left out, and a name it
    left out is derived again.
    """
    dumped = handler(self)
    unset = (set(type(self).recognizer_parameters) | {"name"}) - self.model_fields_set
    for name in unset:
        dumped.pop(name, None)
    return dumped


def _dump_without_none(
    self: BaseRecognizerConfig, *args: Any, **kwargs: Any
) -> Dict[str, Any]:
    """Dump an entry, a method of its model, without None values by default.

    As the former model of the recognizer's entries did: its constructor takes
    the entry's keys as configured, so a None would replace a default.
    """
    kwargs.setdefault("exclude_none", True)
    return BaseModel.model_dump(self, *args, **kwargs)


def _reduce_entry(entry: BaseRecognizerConfig) -> Tuple[Any, ...]:
    """Pickle an entry of a derived model by its recognizer class.

    A custom entry's model needs no class: it's always PatternRecognizer's.
    """
    model = type(entry)
    recognizer_cls = (
        None if issubclass(model, CustomRecognizerConfig) else model.recognizer_class
    )
    return (_restore_entry, (recognizer_cls, entry.__getstate__()))


def _restore_entry(
    recognizer_cls: Optional[type], state: Dict[str, Any]
) -> BaseRecognizerConfig:
    """Rebuild a pickled entry with the model derived for its recognizer."""
    if recognizer_cls is None:
        model = custom_config_model()
    else:
        model = derive_config_model(recognizer_cls)
    entry = model.__new__(model)
    entry.__setstate__(state)
    return entry


def _check_required_settings(entry: BaseRecognizerConfig) -> BaseRecognizerConfig:
    """Reject an enabled entry that doesn't set what its recognizer requires.

    That's the settings and the entity without a default in the nearest
    constructor. A parent's parameter isn't checked: the constructor that
    passes ``**kwargs`` on to the parent may set it. Other registry keys are
    checked when the recognizer is built: the registry passes the name and
    language, and context can come with each language.
    """
    model = type(entry)
    nearest = next(_constructor_chain(model.recognizer_class), None)
    parameters = {} if nearest is None else nearest[2].parameters
    missing = [
        name
        for name, parameter in parameters.items()
        if (name in model.recognizer_parameters or name in _ENTITY_KEYS)
        and parameter.kind in _KEYWORD_KINDS
        and parameter.default is inspect.Parameter.empty
        and not _sets(entry, name, parameters)
    ]
    if entry.enabled and missing:
        recognizer = model.recognizer_class.__name__
        raise ValueError(
            f"{_entry_subject(model, {'name': entry.name})} doesn't set {missing}, "
            f"which {recognizer} requires."
        )
    return entry


def _sets(
    entry: BaseRecognizerConfig, name: str, parameters: Mapping[str, Any]
) -> bool:
    """Return True if a validated entry sets a required key of a constructor.

    The registry turns a non-empty supported_entities into supported_entity
    only for a constructor that takes the singular key and not the plural one.
    A null that the parameter doesn't accept leaves it unset.
    """
    if name == "supported_entity":
        plural_converts = "supported_entities" not in parameters
        return entry.supported_entity is not None or (
            plural_converts and bool(entry.supported_entities)
        )
    if name == "supported_entities":
        return entry.supported_entities is not None
    return name in entry.model_fields_set and (
        getattr(entry, name) is not None
        or _accepts_none(type(entry).recognizer_parameters[name])
    )


def _constructor_chain(
    recognizer_cls: type,
) -> Iterator[Tuple[type, Any, inspect.Signature]]:
    """Yield each class whose constructor parameters are settings of the class.

    With the class come its ``__init__`` and the signature of ``__init__``.
    """
    for klass in recognizer_cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            signature = inspect.signature(init)
        except (TypeError, ValueError):
            return
        yield klass, init, signature
        forwards = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        # Such a constructor's **kwargs take the entry's unknown keys.
        if not forwards or forwards_entry_keys(klass):
            return


def _type_hints(init: Any) -> Dict[str, Any]:
    """Return the annotations of a constructor that can be resolved.

    An annotation can name something that is only imported for type checkers.
    Then the others are resolved one by one, so they keep their types.
    """
    try:
        return typing.get_type_hints(init, include_extras=True)
    except (NameError, TypeError, AttributeError):
        pass
    hints = {}
    for name, annotation in getattr(init, "__annotations__", {}).items():
        # A function with the constructor's globals and this annotation only.
        stub = types.FunctionType(_STUB_CODE, getattr(init, "__globals__", {}))
        stub.__annotations__ = {name: annotation}
        try:
            hints.update(typing.get_type_hints(stub, include_extras=True))
        except (NameError, TypeError, AttributeError):
            continue
    return hints


def _yaml_default(parameter: inspect.Parameter, field_type: Any) -> Any:
    """Return a parameter's default as a value of its field's type.

    For example, regex flags become an int and a tuple becomes a list, as YAML
    would write them. A default that doesn't fit the type is kept as it is. A
    parameter without a default gets None: whether an entry sets it is checked
    separately, so that a disabled entry may leave it out.
    """
    if parameter.default is inspect.Parameter.empty:
        return None
    try:
        return TypeAdapter(field_type).validate_python(parameter.default)
    except ValidationError:
        return parameter.default


def _can_be_a_field(name: str) -> bool:
    """Return False for a name that pydantic reserves on an entry model.

    pydantic keeps names that start with an underscore private, and a field
    can't shadow an attribute of the model, such as model_config.
    """
    return not name.startswith("_") and not hasattr(BaseRecognizerConfig, name)


def _takes_objects(annotation: Any) -> bool:
    """Return True if a parameter annotated so takes objects YAML can't build.

    Such as a client class, a class from an optional dependency that isn't
    installed (None), a name that only type checkers resolve, or a union of
    these. A missing annotation or ``Any`` can take YAML values.
    """
    if annotation is inspect.Parameter.empty or annotation is Any:
        return False
    if isinstance(annotation, str) or annotation is type(None):
        return True
    if isinstance(annotation, type):
        return annotation not in _SCALARS and not issubclass(annotation, Enum)
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is Annotated:
        return _takes_objects(args[0])
    if origin in (Union, types.UnionType):
        return all(_takes_objects(arg) for arg in args if arg is not type(None))
    return False


def _accepts_none(parameter: inspect.Parameter) -> bool:
    """Return True if None is a valid value of the parameter.

    It is when the parameter defaults to None, isn't annotated, or has an
    annotation that allows None.
    """
    return parameter.default is None or _annotation_accepts_none(parameter.annotation)


def _annotation_accepts_none(annotation: Any) -> bool:
    """Return True if an annotation allows None, also inside a union."""
    origin = typing.get_origin(annotation)
    if origin is Annotated:
        return _annotation_accepts_none(typing.get_args(annotation)[0])
    if isinstance(annotation, str) or annotation in (
        inspect.Parameter.empty,
        Any,
        None,
        type(None),
    ):
        return True
    if origin is Literal:
        return None in typing.get_args(annotation)
    if origin in (Union, types.UnionType):
        return any(_annotation_accepts_none(arg) for arg in typing.get_args(annotation))
    return False


def _yaml_type(annotation: Any, takes_chunker_settings: bool = False) -> Any:
    """Return the type that validates a YAML value for a parameter annotation.

    The parts of the annotation that YAML can't express, such as a class built
    in Python, become Any. A text chunker class takes the chunker's settings
    where ``takes_chunker_settings`` is set: for the ``text_chunker`` parameter,
    which the registry turns into a chunker, outside containers.
    ``Annotated`` metadata, such as the strictness of pydantic's StrictBool, is
    kept.
    """
    if (
        annotation is inspect.Parameter.empty
        or annotation is Any
        or isinstance(annotation, str)
    ):
        return Any
    if isinstance(annotation, type):
        if annotation in _SCALARS or issubclass(annotation, Enum):
            return annotation
        if takes_chunker_settings and issubclass(annotation, BaseTextChunker):
            return TextChunkerConfig
        return Any
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is Annotated:
        return Annotated[
            (_yaml_type(args[0], takes_chunker_settings), *annotation.__metadata__)
        ]
    if origin is Literal:
        return annotation
    if origin in (Union, types.UnionType):
        return Union[tuple(_yaml_type(arg, takes_chunker_settings) for arg in args)]
    if origin in _SEQUENCES:
        return List[_yaml_type(args[0])] if args else list
    if origin is frozenset:
        return FrozenSet[_yaml_type(args[0])] if args else frozenset
    if origin in _SETS:
        return Set[_yaml_type(args[0])] if args else set
    if origin in _MAPPINGS:
        if len(args) == 2:
            return Dict[_yaml_type(args[0]), _yaml_type(args[1])]
        return dict
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return Tuple[_yaml_type(args[0]), ...]
        return Tuple[tuple(_yaml_type(arg) for arg in args)] if args else tuple
    return Any


def _entry_subject(model: Type[BaseRecognizerConfig], entry: Mapping[Any, Any]) -> str:
    """Name an entry in a message, by its name only if that's text.

    The name isn't validated yet, and a mistaken one may hold anything.
    """
    recognizer = model.recognizer_class.__name__
    name = entry.get("name")
    if isinstance(name, str):
        return f"{recognizer} entry '{name}'"
    return f"A {recognizer} entry"


def _unknown_keys_message(
    model: Type[BaseRecognizerConfig], entry: Mapping[str, Any], unknown: List[Any]
) -> str:
    """Name the unknown keys, likely typos and the accepted keys, not values."""
    accepted = sorted(model.model_fields)
    labels = [_key_label(key) for key in unknown]
    message = f"{_entry_subject(model, entry)} doesn't take {labels}."
    for label in labels:
        stem = label.removesuffix("…")
        match = get_close_matches(stem, accepted, n=1, cutoff=TYPO_CUTOFF)
        if match:
            message += f" Did you mean '{match[0]}' instead of '{label}'?"
    return f"{message} Accepted keys: {accepted}."


def _key_label(key: Any) -> str:
    """Show an unknown key without what may follow it by mistake.

    In a YAML flow mapping, a missing space after a colon makes the value part
    of the key, as in ``{azure_ai_key:value}``. So a message shows only the
    text before the first colon, equals sign or space, and at most
    _KEY_LABEL_LENGTH characters, ending with an ellipsis where it cuts.
    """
    text = str(key)
    label = re.split(r"[:=\s]", text, maxsplit=1)[0][:_KEY_LABEL_LENGTH]
    return label if label == text else f"{label}…"
