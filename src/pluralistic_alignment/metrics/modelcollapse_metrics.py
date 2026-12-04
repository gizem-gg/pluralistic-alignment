"""Distribution metrics per chain and round: unigram perplexity/entropy and next-token collapse."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pluralistic_alignment.schema import ChainKey

NTOP = 100
COLLAPSE_THRESHOLD = 0.99
MAX_LENGTH = 512


def _unigram_entropy_bits(tokens: list[str]) -> tuple[float, int]:
    """(Shannon entropy in bits, number of unique tokens)."""
    n = len(tokens)
    freq = Counter(tokens)
    h = -sum((c / n) * math.log2(c / n) for c in freq.values())
    return h, len(freq)


def text_perplexity(tokenizer: Any, text: str, normalized: bool = False) -> float | None:
    """Unigram perplexity 2^H (effective number of distinct tokens); None for empty text.

    normalized=True divides by the number of unique tokens (evenness).
    """
    tokens = tokenizer.tokenize(text, add_special_tokens=False)
    if not tokens:
        return None
    h, v = _unigram_entropy_bits(tokens)
    ppl = 2**h
    return ppl / v if normalized else ppl


def text_entropy(tokenizer: Any, text: str, normalized: bool = True) -> float | None:
    """Unigram Shannon entropy in bits; None for empty text.

    normalized=True divides by log2(V), V = unique tokens, giving evenness in [0, 1].
    """
    tokens = tokenizer.tokenize(text, add_special_tokens=False)
    if not tokens:
        return None
    h, v = _unigram_entropy_bits(tokens)
    if not normalized:
        return h
    return 0.0 if v == 1 else h / math.log2(v)


def gini_coefficient(q: Any, normalize: bool = False) -> float | None:
    """Gini of a probability vector; higher = mass concentrated on few tokens.

    normalize=True rescales by m/(m-1) so the maximum is 1.
    """
    q = np.sort(np.asarray(q, dtype=np.float64))
    m, total = q.size, q.sum()
    if m == 0 or total == 0:
        return None
    ranks = np.arange(1, m + 1)
    g = 2 * np.sum(ranks * q) / (m * total) - (m + 1) / m
    if normalize and m > 1:
        g *= m / (m - 1)
    return float(g)


@torch.inference_mode()
def _top_probs(model: Any, tokenizer: Any, prompt: str, ntop: int, max_length: int) -> list[float]:
    """Top-`ntop` next-token probabilities after `prompt`."""
    model.eval()
    ctx = getattr(model.config, "max_position_embeddings", None)
    if ctx is not None:
        max_length = min(max_length, ctx)
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if tokenizer.bos_token_id is not None:
        ids = [tokenizer.bos_token_id, *ids]
    ids = ids[-max_length:]
    if not ids:
        raise ValueError("Empty prompt and no BOS token available.")
    input_ids = torch.tensor([ids], device=model.device)
    probs = F.softmax(model(input_ids).logits[:, -1, :].float(), dim=-1)
    return torch.topk(probs, min(ntop, probs.size(-1)), dim=-1).values[0].tolist()


def next_token_distribution_metrics(
    model: Any,
    tokenizer: Any,
    prompt: str,
    ntop: int = NTOP,
    threshold: float = COLLAPSE_THRESHOLD,
    normalize_gini: bool = False,
) -> dict[str, float | int | None]:
    """Collapse metrics on the top-`ntop` next-token distribution (keep ntop fixed across models)."""
    q = np.asarray(_top_probs(model, tokenizer, prompt, ntop, MAX_LENGTH), dtype=np.float64)
    max_prob = float(q.max())
    return {
        "gini": gini_coefficient(q, normalize=normalize_gini),
        "max_probability": max_prob,
        "topk_mass": float(q.sum()),
        "collapsed": int(max_prob > threshold),
    }


def compute_text_distribution(chains: Mapping[ChainKey, list[str]], tokenizer: Any) -> pd.DataFrame:
    """One row per chain and round with `text_perplexity` and `text_entropy`."""
    rows: list[dict[str, Any]] = []
    for key, texts in chains.items():
        for t, text in enumerate(texts):
            rows.append({
                **key.fields(),
                "t": t,
                "text_perplexity": text_perplexity(tokenizer, text),
                "text_entropy": text_entropy(tokenizer, text),
            })
    return pd.DataFrame(rows)


def compute_next_token_metrics(
    chains: Mapping[ChainKey, list[str]],
    model: Any,
    tokenizer: Any,
    ntop: int = NTOP,
    threshold: float = COLLAPSE_THRESHOLD,
) -> pd.DataFrame:
    """One row per chain and round with `gini`, `max_probability`, `topk_mass`, `collapsed`.

    Each round's text is used as the prompt for the next-token distribution.
    """
    rows: list[dict[str, Any]] = []
    for key, texts in chains.items():
        for t, text in enumerate(texts):
            metrics = next_token_distribution_metrics(model, tokenizer, text, ntop, threshold)
            rows.append({**key.fields(), "t": t, **metrics})
    return pd.DataFrame(rows)