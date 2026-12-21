"""Similarity of each round to the chain's own starting text."""

import numpy as np
import pytest

from pluralistic_alignment.metrics.semantic import compute_round0_similarity
from pluralistic_alignment.schema import ChainKey


def test_every_round_is_compared_with_round_zero() -> None:
    """Not with the previous round."""
    key = ChainKey("wikipedia", "wiki-001", "AAE", "model", "A0")
    vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])

    df = compute_round0_similarity({key: vectors})

    assert df["t"].tolist() == [1, 2]
    assert df["similarity_to_round0"].tolist() == pytest.approx([0.6, 0.0])
