"""Tests for embedding normalization (no model download)."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from pluralistic_alignment.metrics.semantic import encode


class HalfPrecisionEmbedder:
    """Returns float16 vectors that are not unit length."""

    def encode(self, sentences: Sequence[str], **_: Any) -> np.ndarray:
        """One random vector per sentence."""
        rng = np.random.default_rng(0)
        return rng.standard_normal((len(sentences), 1024)).astype(np.float16)


def test_encode_returns_float32_unit_vectors() -> None:
    """Self-similarity is 1 within float32 error."""
    vectors = encode(HalfPrecisionEmbedder(), ["a", "b", "c"])

    assert vectors.dtype == np.float32
    np.testing.assert_allclose((vectors * vectors).sum(axis=1), 1.0, atol=1e-6)
