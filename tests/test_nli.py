"""Tests for claim-level NLI content preservation (no model download)."""

from collections.abc import Sequence

import pytest

from pluralistic_alignment.metrics.nli import (
    compute_nli_preservation,
    premise_windows,
    split_claims,
)
from pluralistic_alignment.schema import ChainKey

KEY = ChainKey("wikipedia", "wiki-001", "AAE", "model", "A0")


class FakeNLI:
    """Entailed if the claim is in the premise, contradicted if it says "not"."""

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[str]:
        """One label per pair."""
        return [
            "entailment" if h in p else "contradiction" if "not" in h else "neutral"
            for p, h in pairs
        ]


def test_additions_and_omissions_are_separated_by_direction() -> None:
    """One claim kept, one dropped, one negated, one added."""
    chains = {KEY: ["A is red. B is big.", "A is red. B is not big. C is new."]}

    row = compute_nli_preservation(chains, FakeNLI()).iloc[0]

    assert row["t"] == 1
    assert row["nli_edit_supported"] == pytest.approx(1 / 3)
    assert row["nli_edit_contradicted"] == pytest.approx(1 / 3)
    assert row["nli_original_retained"] == pytest.approx(0.5)
    assert row["nli_original_contradicted"] == 0.0


def test_split_claims_keeps_german_dates_and_abbreviations() -> None:
    """Ordinals and "z. B." do not end a sentence."""
    text = "Er kam am 3. Mai an. Das war 1990. Es gilt z. B. hier."
    assert split_claims(text) == [
        "Er kam am 3. Mai an.",
        "Das war 1990.",
        "Es gilt z. B. hier.",
    ]


def test_premise_windows_cover_every_sentence_with_overlap() -> None:
    """Long premises are split and neighbouring windows share a sentence."""
    windows = premise_windows("One two. Three four. Five six.", max_words=4)
    assert windows == [
        "One two. Three four.",
        "Three four. Five six.",
    ]
