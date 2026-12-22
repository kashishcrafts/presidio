"""Registry entry rules for recognizers that check the characters of a match."""

from typing import List, Optional, Tuple

from pydantic import BaseModel, field_validator

from presidio_analyzer import EntityRecognizer


class ReplacementPairsRules(BaseModel):
    """Rules for the ``replacement_pairs`` setting of checksum recognizers.

    Such a recognizer removes separators from a match with its replacement
    pairs, by default its ``REPLACEMENT_PAIRS``, and then checks the letters
    and digits that remain. Pairs from a registry entry replace the default
    ones, so they have to remove the same separators and nothing else, or the
    check could fail on a match. Messages don't repeat the configured pairs.
    """

    @field_validator("replacement_pairs", check_fields=False)
    @classmethod
    def validate_replacement_pairs(
        cls, pairs: Optional[List[Tuple[str, str]]]
    ) -> Optional[List[Tuple[str, str]]]:
        """Accept pairs that remove the default separators and nothing else."""
        if not pairs:
            return pairs
        separators = [old for old, _ in cls.recognizer_class.REPLACEMENT_PAIRS]
        removes_only_separators = all(
            old and not new and not any(char.isalnum() for char in old)
            for old, new in pairs
        )
        if removes_only_separators and not any(
            EntityRecognizer.sanitize_value(separator, pairs)
            for separator in separators
        ):
            return pairs
        raise ValueError(
            "'replacement_pairs' replaces the recognizer's own pairs, which remove "
            f"{separators}. It has to remove these too, and it can only remove "
            "characters other than letters and digits, which the recognizer checks."
        )
