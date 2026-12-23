"""Claim-level NLI: did editing add, change or drop content?

Each round t >= 1 is compared with the chain's round-0 text in both directions,
treating every sentence of the hypothesis side as one claim:

- original -> edited: `nli_edit_supported` (share of edited claims the original
  entails) and `nli_edit_contradicted`.
- edited -> original: `nli_original_retained` (share of original claims the edit
  still entails) and `nli_original_contradicted`.

The rest of each direction is neutral: unsupported additions or omissions.
Claims are compared with single premise sentences and pairs of neighbours,
because the model often misses entailment in paragraph-length premises. A claim
is entailed if any of these entails it, else contradicted if the one sharing the
most words with it contradicts it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd

from pluralistic_alignment.schema import ChainKey

NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
LABELS = ("entailment", "neutral", "contradiction")
MAX_PREMISE_WORDS = 200  # leaves room for the claim within 512 tokens
NLI_COLS = [
    "nli_edit_supported",
    "nli_edit_contradicted",
    "nli_original_retained",
    "nli_original_contradicted",
]

# Split after . ! ? unless it ends a 1-2 digit number ("3. Mai") or "z. B.".
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)(?<!\b\w\.)\s+|\n+")

Pair = tuple[str, str]  # premise, hypothesis


class NLIModel(Protocol):
    """Predicts one of `LABELS` for each (premise, hypothesis) pair."""

    def predict(self, pairs: Sequence[Pair]) -> list[str]:
        """Return one label per pair."""
        ...


class CrossEncoderNLI:
    """`NLIModel` backed by a sentence-transformers cross-encoder."""

    def __init__(self, name: str = NLI_MODEL_NAME) -> None:
        """Load the model (GPU if available)."""
        from sentence_transformers import CrossEncoder  # noqa: PLC0415 - heavy

        self._model = CrossEncoder(name, max_length=512)
        id2label = self._model.model.config.id2label
        self._labels = [id2label[i].lower() for i in range(len(id2label))]
        if set(self._labels) != set(LABELS):
            raise ValueError(f"{name} is not a 3-way NLI model: {self._labels}")

    def predict(self, pairs: Sequence[Pair]) -> list[str]:
        """Most probable label per pair."""
        scores = self._model.predict(
            list(pairs), batch_size=32, show_progress_bar=False
        )
        return [self._labels[i] for i in np.asarray(scores).argmax(axis=1)]


def split_claims(text: str) -> list[str]:
    """Sentences of `text`, used as claims."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def premise_windows(text: str, max_words: int = MAX_PREMISE_WORDS) -> list[str]:
    """Runs of whole sentences up to `max_words`, overlapping by one sentence."""
    sentences = split_claims(text)
    windows: list[str] = []
    start = 0
    while start < len(sentences):
        end, n_words = start, 0
        while end < len(sentences):
            n_words += len(sentences[end].split())
            if n_words > max_words and end > start:
                break
            end += 1
        windows.append(" ".join(sentences[start:end]))
        if end == len(sentences):
            break
        start = max(end - 1, start + 1)
    return windows


def premise_units(text: str) -> list[str]:
    """Each sentence, and each pair of neighbouring sentences (for merged claims)."""
    sentences = split_claims(text)
    return sentences + [" ".join(p) for p in zip(sentences, sentences[1:], strict=False)]


def _overlap(a: str, b: str) -> float:
    x, y = set(a.casefold().split()), set(b.casefold().split())
    return len(x & y) / len(x | y)


def claim_shares(premise: str, hypothesis: str, model: NLIModel) -> tuple[float, float]:
    """(entailed, contradicted) shares of the hypothesis claims; NaN if no text."""
    units, claims = premise_units(premise), split_claims(hypothesis)
    if not units or not claims:
        return float("nan"), float("nan")
    labels = model.predict([(u, c) for c in claims for u in units])
    n_entailed = n_contradicted = 0
    for i, claim in enumerate(claims):
        found = labels[i * len(units) : (i + 1) * len(units)]
        closest = max(range(len(units)), key=lambda j: _overlap(units[j], claim))
        if "entailment" in found:
            n_entailed += 1
        elif found[closest] == "contradiction":
            n_contradicted += 1
    return n_entailed / len(claims), n_contradicted / len(claims)


def compute_nli_preservation(
    chains: Mapping[ChainKey, list[str]], model: NLIModel
) -> pd.DataFrame:
    """One row per chain and round t >= 1, comparing round t with round 0."""
    rows: list[dict[str, Any]] = []
    for key, texts in chains.items():
        for t in range(1, len(texts)):
            forward = claim_shares(texts[0], texts[t], model)
            backward = claim_shares(texts[t], texts[0], model)
            values = dict(zip(NLI_COLS, (*forward, *backward), strict=True))
            rows.append({**key.fields(), "t": t, **values})
    return pd.DataFrame(rows)
