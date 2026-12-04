import math
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F


def text_perplexity(tokenizer, text, normalized=False):
    """Unigram perplexity (2^H) of the tokenizer tokens; effective number of distinct tokens.
    normalized=True returns perplexity / V, V = unique tokens."""
    tokens = tokenizer.tokenize(text, add_special_tokens=False)
    n = len(tokens)
    if n == 0:
        return float("nan")
    freq = Counter(tokens)
    H = -sum((c / n) * math.log2(c / n) for c in freq.values())
    ppl = 2 ** H
    return ppl / len(freq) if normalized else ppl


def text_entropy(tokenizer, text, normalized=True):
    """Unigram Shannon entropy (bits); normalized by log2(V) gives evenness in [0, 1]."""
    tokens = tokenizer.tokenize(text, add_special_tokens=False)
    n = len(tokens)
    if n == 0:
        return float("nan")
    freq = Counter(tokens)
    V = len(freq)
    H = -sum((c / n) * math.log2(c / n) for c in freq.values())
    if not normalized:
        return H
    if V == 1:
        return 0.0
    return H / math.log2(V)


def gini_coefficient(q, normalize=False):
    """Gini of a probability vector. Higher = mass concentrated on few tokens."""
    q = np.sort(np.asarray(q, dtype=np.float64))
    m, total = q.size, q.sum()
    if m == 0 or total == 0:
        return float("nan")
    ranks = np.arange(1, m + 1)
    g = 2 * np.sum(ranks * q) / (m * total) - (m + 1) / m
    if normalize and m > 1:
        g *= m / (m - 1)
    return float(g)


# --- helpers required by next_token_distribution_metrics ---
def _context_limit(model, max_length):
    ctx = getattr(model.config, "max_position_embeddings", None)
    return min(max_length, ctx) if ctx is not None else max_length


@torch.inference_mode()
def _top_probs(model, tokenizer, prompt, ntop=100, max_length=512):
    model.eval()
    max_length = _context_limit(model, max_length)
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if tokenizer.bos_token_id is not None:
        ids = [tokenizer.bos_token_id] + ids
    ids = ids[-max_length:]
    if not ids:
        raise ValueError("Empty prompt and no BOS token available.")
    input_ids = torch.tensor([ids], device=model.device)
    probs = F.softmax(model(input_ids).logits[:, -1, :].float(), dim=-1)
    k = min(ntop, probs.size(-1))
    return torch.topk(probs, k, dim=-1).values[0].tolist()


def next_token_distribution_metrics(
    model, tokenizer, prompt, ntop=100, threshold=0.99, normalize_gini=False
):
    """Collapse metrics on the top-`ntop` next-token distribution of one prompt.
    Keep ntop fixed when comparing models (Gini ignores the tail)."""
    q = np.asarray(_top_probs(model, tokenizer, prompt, ntop), dtype=np.float64)
    max_prob = float(q.max())
    return {
        "gini": gini_coefficient(q, normalize=normalize_gini),
        "max_probability": max_prob,
        "topk_mass": float(q.sum()),
        "collapsed": int(max_prob > threshold),
    }