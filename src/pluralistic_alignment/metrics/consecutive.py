"""Similarity between consecutive rounds: how much each editing step changes the text.

Round t is compared with round t-1 of the same chain, so there are no rows for
t=0. 1.0 means the step left the text unchanged under that measure:

- `step_semantic_similarity`: embedding cosine (change in meaning).
- `step_jaccard`: token-set Jaccard (change in vocabulary; ignores word order).
- `step_edit_similarity`: 1 - normalized token Levenshtein distance (share of
  the text left in place; sensitive to word order).

The token measures ignore case and whitespace, but not punctuation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from pluralistic_alignment.metrics.diversity import jaccard
from pluralistic_alignment.metrics.variety.markers import normalize
from pluralistic_alignment.schema import ChainKey

STEP_COLS = ["step_semantic_similarity", "step_jaccard", "step_edit_similarity"]


def compute_step_similarity(
    chains: Mapping[ChainKey, list[str]],
    embeddings: Mapping[ChainKey, np.ndarray],
) -> pd.DataFrame:
    """One row per chain and round t >= 1, comparing round t with round t-1.

    `embeddings` holds one unit-normalized (rounds, dim) matrix per chain, as
    returned by `metrics.semantic.compute_embeddings`.
    """
    rows: list[dict[str, Any]] = []
    for key, texts in chains.items():
        vecs = embeddings[key]
        tokens = [normalize(text).split() for text in texts]
        for t in range(1, len(texts)):
            previous, current = tokens[t - 1], tokens[t]
            rows.append(
                {
                    **key.fields(),
                    "t": t,
                    "step_semantic_similarity": float(vecs[t] @ vecs[t - 1]),
                    "step_jaccard": jaccard(set(previous), set(current)),
                    "step_edit_similarity": float(
                        Levenshtein.normalized_similarity(previous, current)
                    ),
                }
            )
    return pd.DataFrame(rows)
