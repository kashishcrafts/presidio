import pytest

from presidio_analyzer.predefined_recognizers import (
    AbaRoutingRecognizer,
    AuAbnRecognizer,
    AuAcnRecognizer,
    AuMedicareRecognizer,
    AuTfnRecognizer,
    CreditCardRecognizer,
    ItVatCodeRecognizer,
    MedicalLicenseRecognizer,
    NhsRecognizer,
    UsNpiRecognizer,
)
from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider

CHECKSUM_RECOGNIZERS = [
    AbaRoutingRecognizer,
    AuAbnRecognizer,
    AuAcnRecognizer,
    AuMedicareRecognizer,
    AuTfnRecognizer,
    CreditCardRecognizer,
    ItVatCodeRecognizer,
    MedicalLicenseRecognizer,
    NhsRecognizer,
    UsNpiRecognizer,
]


def _registry(name, pairs, strict=False):
    return RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["en"],
            "strict": strict,
            "recognizers": [{"name": name, "replacement_pairs": pairs}],
        }
    )


def _rule_message(recognizer_cls):
    separators = [old for old, _ in recognizer_cls.REPLACEMENT_PAIRS]
    return (
        "'replacement_pairs' replaces the recognizer's own pairs, which remove "
        f"{separators}. It has to remove these too, and it can only remove "
        "characters other than letters and digits, which the recognizer checks."
    )


@pytest.mark.parametrize(
    "recognizer_cls", CHECKSUM_RECOGNIZERS, ids=lambda cls: cls.__name__
)
def test_pairs_that_keep_a_separator_are_ignored_unless_strict(recognizer_cls):
    name = recognizer_cls.__name__

    with pytest.warns(DeprecationWarning) as caught:
        (recognizer,) = (
            _registry(name, [["/", ""]]).create_recognizer_registry().recognizers
        )

    assert [
        str(warning.message)
        for warning in caught
        if str(warning.message).startswith(name)
    ] == [
        f"{name} entry '{name}' has invalid values for ['replacement_pairs'], so "
        "these settings are ignored and the recognizer keeps its defaults: "
        f"'replacement_pairs': {_rule_message(recognizer_cls).rstrip('.')}. "
        "Invalid values will be rejected in the next major release; set strict: "
        "true in the registry configuration to reject them now."
    ]
    assert recognizer.replacement_pairs == list(recognizer_cls.REPLACEMENT_PAIRS)
    with pytest.raises(ValueError) as error:
        _registry(name, [["/", ""]], strict=True)
    assert error.value.__cause__.errors()[0]["msg"] == (
        f"Value error, {_rule_message(recognizer_cls)}"
    )


def test_ignored_pairs_leave_the_checksum_working():
    """Without the space among the pairs, the checksum would read a space."""
    with pytest.warns(DeprecationWarning):
        (recognizer,) = (
            _registry("NhsRecognizer", [["-", ""]])
            .create_recognizer_registry()
            .recognizers
        )

    assert recognizer.analyze("123 456 7890", ["UK_NHS"]) == []
    assert [
        (result.start, result.end, result.score)
        for result in recognizer.analyze("221 395 1837", ["UK_NHS"])
    ] == [(0, 12, 1.0)]


def test_pairs_that_remove_the_separators_reach_the_recognizer():
    pairs = [["-", ""], [" ", ""], [".", ""]]

    (recognizer,) = (
        _registry("NhsRecognizer", pairs, strict=True)
        .create_recognizer_registry()
        .recognizers
    )

    assert recognizer.replacement_pairs == [("-", ""), (" ", ""), (".", "")]


@pytest.mark.parametrize("pairs", [[], None], ids=["empty", "null"])
def test_no_pairs_keep_the_recognizer_pairs(pairs):
    (recognizer,) = (
        _registry("NhsRecognizer", pairs, strict=True)
        .create_recognizer_registry()
        .recognizers
    )

    assert recognizer.replacement_pairs == [("-", ""), (" ", "")]


@pytest.mark.parametrize(
    "pairs",
    [
        [["-", " "], [" ", ""]],
        [["-", ""], [" ", ""], ["0", ""]],
        [["-", ""], [" ", ""], ["", ""]],
    ],
    ids=["replaces-a-separator", "removes-a-digit", "empty-search"],
)
def test_pairs_that_change_more_than_separators_are_rejected(pairs):
    with pytest.raises(ValueError) as error:
        _registry("NhsRecognizer", pairs, strict=True)

    assert error.value.__cause__.errors()[0]["msg"] == (
        f"Value error, {_rule_message(NhsRecognizer)}"
    )
