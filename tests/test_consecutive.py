"""Tests for similarity between consecutive editing rounds."""

import numpy as np
import pytest

from pluralistic_alignment.metrics.consecutive import compute_step_similarity
from pluralistic_alignment.schema import ChainKey

KEY = ChainKey("wikipedia", "wiki-001", "AAE", "model", "A0")


def test_step_similarity_compares_each_round_with_the_previous_one() -> None:
    """Unchanged, reordered and fully rewritten steps."""
    chains = {KEY: ["a b c d", "A  b c d", "d c b a", "w x y z"]}
    embeddings = {KEY: np.array([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.8, -0.6]])}

    df = compute_step_similarity(chains, embeddings)

    assert df["t"].tolist() == [1, 2, 3]
    assert df["step_semantic_similarity"].tolist() == pytest.approx([1.0, 0.6, 0.0])
    assert df["step_jaccard"].tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert df["step_edit_similarity"].tolist() == pytest.approx([1.0, 0.0, 0.0])
