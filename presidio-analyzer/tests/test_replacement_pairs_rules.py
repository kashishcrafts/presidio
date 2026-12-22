import pytest

from presidio_analyzer.recognizer_registry import RecognizerRegistryProvider

DASH_AND_SPACE = [("-", ""), (" ", "")]
# Each recognizer whose check could fail on pairs from a registry entry, with
# its own pairs.
CHECKED_RECOGNIZERS = [
    ("AbaRoutingRecognizer", [("-", "")]),
    ("AuAbnRecognizer", DASH_AND_SPACE),
    ("AuAcnRecognizer", DASH_AND_SPACE),
    ("AuMedicareRecognizer", DASH_AND_SPACE),
    ("AuTfnRecognizer", DASH_AND_SPACE),
    ("CreditCardRecognizer", DASH_AND_SPACE),
    ("EsNieRecognizer", DASH_AND_SPACE),
    ("EsNifRecognizer", DASH_AND_SPACE),
    ("ItVatCodeRecognizer", [("-", ""), (" ", ""), ("_", "")]),
    ("MedicalLicenseRecognizer", DASH_AND_SPACE),
    ("NhsRecognizer", DASH_AND_SPACE),
    ("UsNpiRecognizer", DASH_AND_SPACE),
]


def _registry(name, pairs, strict=False, language="en"):
    return RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": [language],
            "strict": strict,
            "recognizers": [{"name": name, "replacement_pairs": pairs}],
        }
    )


def _rule_message(own_pairs):
    separators = [old for old, _ in own_pairs]
    return (
        "'replacement_pairs' replaces the recognizer's own pairs, which remove "
        f"{separators}. It has to remove these too, and it can only remove "
        "characters other than letters and digits, which the recognizer checks."
    )


@pytest.mark.parametrize("name, own_pairs", CHECKED_RECOGNIZERS)
def test_pairs_that_keep_a_separator_are_ignored_unless_strict(name, own_pairs):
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
        f"'replacement_pairs': {_rule_message(own_pairs).rstrip('.')}. "
        "Invalid values will be rejected in the next major release; set strict: "
        "true in the registry configuration to reject them now."
    ]
    assert recognizer.replacement_pairs == own_pairs
    with pytest.raises(ValueError) as error:
        _registry(name, [["/", ""]], strict=True)
    assert error.value.__cause__.errors()[0]["msg"] == (
        f"Value error, {_rule_message(own_pairs)}"
    )


@pytest.mark.parametrize(
    "name, pairs, language, entity, text, end",
    [
        # Without the space among the pairs, the checksum would read a space.
        ("NhsRecognizer", [["-", ""]], "en", "UK_NHS", "221 395 1837", 12),
        # Without the zeros, the check would find no number.
        ("EsNifRecognizer", [["0", ""]], "es", "ES_NIF", "00000000T", 9),
    ],
    ids=["nhs", "es-nif"],
)
def test_ignored_pairs_leave_the_check_working(
    name, pairs, language, entity, text, end
):
    with pytest.warns(DeprecationWarning):
        (recognizer,) = (
            _registry(name, pairs, language=language)
            .create_recognizer_registry()
            .recognizers
        )

    assert [
        (result.start, result.end, result.score)
        for result in recognizer.analyze(text, [entity])
    ] == [(0, end, 1.0)]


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
        f"Value error, {_rule_message(DASH_AND_SPACE)}"
    )
