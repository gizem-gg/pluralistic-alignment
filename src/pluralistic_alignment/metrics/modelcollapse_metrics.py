# -*- coding: utf-8 -*-
"""model_collapse_metrics.py

Metrics for studying next-token distributions, perplexity and lexical diversity
(e.g. to monitor model collapse across checkpoints).

Sections:
    1. LM-based metrics   : model_perplexity, model_perplexity_viz,
                            next_token_confidence, NTP
    2. Lexical metrics    : text_perplexity, text_entropy, lang_entropy,
                            TTR, MATTR, remove_stopwords
    3. spaCy helpers      : count_tokens, stats, avg
    4. Collapse metrics   : gini_coefficient, next_token_distribution_metrics,
                            evaluate_next_token_metrics

Heavy resources (spaCy models, NLTK data) are loaded lazily on first use,
so importing this module is cheap.
"""

import math
import re
import statistics
import string
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------
# Lazy resource loaders
# ----------------------------------------------------------------------
_STOP_WORDS = None
_NLP = None
_NLP_POS = None
_STEMMER = None


def get_stop_words():
    """English NLTK stopwords (downloaded only if missing)."""
    global _STOP_WORDS
    if _STOP_WORDS is None:
        import nltk
        from nltk.corpus import stopwords
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            nltk.download("stopwords", quiet=True)
        _STOP_WORDS = set(stopwords.words("english"))
    return _STOP_WORDS


def get_nlp():
    """spaCy pipeline with the TextDescriptives components used by stats()."""
    global _NLP
    if _NLP is None:
        import spacy
        import textdescriptives as td  # noqa: F401  (registers the components)
        _NLP = spacy.load("en_core_web_lg")
        _NLP.add_pipe("textdescriptives/descriptive_stats")
        _NLP.add_pipe("textdescriptives/readability")
        _NLP.add_pipe("textdescriptives/information_theory")
    return _NLP


def get_nlp_pos():
    """Lightweight spaCy pipeline for POS tagging only."""
    global _NLP_POS
    if _NLP_POS is None:
        import spacy
        # Check that token.pos_ is still populated with your spaCy version.
        _NLP_POS = spacy.load("en_core_web_lg",
                              exclude=["parser", "ner", "lemmatizer"])
    return _NLP_POS


def get_stemmer():
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import PorterStemmer
        _STEMMER = PorterStemmer()
    return _STEMMER


# ----------------------------------------------------------------------
# 1. LM-based metrics
# ----------------------------------------------------------------------
def _context_limit(model, max_length):
    """Cap max_length at the model's context window, if known."""
    ctx = getattr(model.config, "max_position_embeddings", None)
    return min(max_length, ctx) if ctx is not None else max_length


def _bos_id(tokenizer):
    """BOS if available, otherwise EOS (e.g. GPT-2)."""
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.eos_token_id
    if bos is None:
        raise ValueError("Tokenizer has neither a BOS nor an EOS token.")
    return bos


def _scoring_inputs(model, tokenizer, text, max_length):
    """Tokenize `text` and prepend BOS so that the first real token is scored.

    Special tokens are disabled to avoid a duplicated BOS (e.g. Llama);
    one slot is reserved for the BOS added manually.
    Texts longer than max_length are truncated (only the first chunk is scored).
    """
    max_length = _context_limit(model, max_length)
    bos = _bos_id(tokenizer)
    enc = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=max_length - 1, add_special_tokens=False)
    bos_t = torch.tensor([[bos]], dtype=enc["input_ids"].dtype)
    return torch.cat([bos_t, enc["input_ids"]], dim=1).to(model.device)


@torch.inference_mode()
def model_perplexity(model, tokenizer, text, max_length=512):
    """Perplexity of `text` under a causal LM (first max_length tokens only)."""
    model.eval()  # disable dropout
    input_ids = _scoring_inputs(model, tokenizer, text, max_length)

    # Need at least one real token to have a prediction target
    if input_ids.size(1) < 2:
        return float("nan")

    # float32 for numerical stability (fp16/bf16 models)
    logits = model(input_ids).logits.float()

    # Shift so that position t predicts token t+1
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    # Mean negative log-likelihood per token
    nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="mean",
    )
    return torch.exp(nll).item()


@torch.inference_mode()
def model_perplexity_viz(model, tokenizer, text, max_length=512):
    """Perplexity plus an ordered per-token list (repeated tokens preserved)."""
    model.eval()
    input_ids = _scoring_inputs(model, tokenizer, text, max_length)

    if input_ids.size(1) < 2:
        return float("nan"), []

    logits = model(input_ids).logits.float()
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    # Log-probability of each actual token
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = torch.gather(
        log_probs, 2, shift_labels.unsqueeze(-1)
    ).squeeze(-1)[0]  # shape: [seq_len - 1]

    ppl = torch.exp(-token_log_probs.mean()).item()

    tokens = tokenizer.convert_ids_to_tokens(shift_labels[0])
    token_info = [
        {
            "position": i,
            "token": tok,
            "prob": math.exp(lp),
            "surprisal_bits": -lp / math.log(2),
        }
        for i, (tok, lp) in enumerate(zip(tokens, token_log_probs.tolist()))
    ]
    return ppl, token_info


def _next_token_probs(model, tokenizer, prompt, max_length):
    """Next-token probability vector (float32, shape [vocab]) after `prompt`."""
    model.eval()
    max_length = _context_limit(model, max_length)

    # No trailing special tokens
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    # Prepend BOS if the tokenizer defines one (e.g. Llama)
    if tokenizer.bos_token_id is not None:
        ids = [tokenizer.bos_token_id] + ids

    # Keep the last max_length tokens (most relevant for next-token prediction)
    ids = ids[-max_length:]
    if not ids:
        raise ValueError("Empty prompt and no BOS token available.")
    input_ids = torch.tensor([ids], device=model.device)

    logits = model(input_ids).logits[:, -1, :].float()
    return F.softmax(logits, dim=-1)


@torch.inference_mode()
def next_token_confidence(model, tokenizer, document, max_length=512):
    """Highest next-token probability after `document`, and the token itself."""
    probs = _next_token_probs(model, tokenizer, document, max_length)
    max_prob, token_id = probs.max(dim=-1)
    return max_prob.item(), tokenizer.decode(token_id.item())


@torch.inference_mode()
def NTP(model, tokenizer, prompt, ntop=100, max_length=512, decode=True):
    """Top-`ntop` next-token distribution after `prompt` (Next Token Prediction).

    Set decode=False to skip converting ids to strings when only the
    probabilities are needed (e.g. for the collapse metrics).
    """
    probs = _next_token_probs(model, tokenizer, prompt, max_length)

    k = min(ntop, probs.size(-1))
    top_probs, top_ids = torch.topk(probs, k, dim=-1)
    top_ids = top_ids[0].tolist()

    return {
        "ids": top_ids,
        "tokens": [tokenizer.decode([i]) for i in top_ids] if decode else None,
        "probs": top_probs[0].tolist(),
    }


# ----------------------------------------------------------------------
# 2. Lexical metrics
# ----------------------------------------------------------------------
# Runs of Unicode letters (no digits, underscores or punctuation)
LETTERS = re.compile(r"[^\W\d_]+")

# ASCII punctuation plus typographic quotes and dashes
PUNCT = string.punctuation + "\u201c\u201d\u2018\u2019\u00ab\u00bb\u2013\u2014\u2026"


def _letter_tokens(text, stop_words=None):
    """Lowercased letter-only tokens with stopwords removed, in one pass."""
    if stop_words is None:
        stop_words = get_stop_words()
    return [t for t in LETTERS.findall(text.lower()) if t not in stop_words]


def remove_stopwords(text, stop_words=None):
    """Drop stopwords but keep the original words (and their punctuation).

    remove_stopwords("The cat, and the dog.") -> "cat, dog."
    """
    if stop_words is None:
        stop_words = get_stop_words()
    kept = [w for w in text.split()
            if w.strip(PUNCT).lower() not in stop_words]
    return " ".join(kept)


def text_perplexity(tokenizer, text, normalized=False):
    """Unigram perplexity of the text itself (no language model involved).

    Equals the effective number of distinct tokens, from 1 to V.
    normalized=True returns perplexity / V (evenness).
    """
    tokens = tokenizer.tokenize(text, add_special_tokens=False)
    n = len(tokens)
    if n == 0:
        return float("nan")

    freq = Counter(tokens)
    H = -sum((c / n) * math.log2(c / n) for c in freq.values())  # bits
    ppl = 2 ** H
    return ppl / len(freq) if normalized else ppl


def text_entropy(tokenizer, text, normalized=True):
    """Unigram Shannon entropy (bits) of the tokenizer tokens.

    normalized=True divides by log2(V), V = number of unique tokens, giving
    the evenness of the distribution in [0, 1].
    """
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


def lang_entropy(text, stop_words=None):
    """Lexical entropy of stopword-filtered words, normalized by log(n).

    n = number of tokens, so the score is 1 only if every token is unique
    (closeness to all-unique), unlike text_entropy which normalizes by log(V).
    """
    tokens = _letter_tokens(text, stop_words)
    n = len(tokens)
    if n <= 1:
        return 0.0

    counts = Counter(tokens)
    H = -sum((c / n) * math.log(c / n) for c in counts.values())
    return H / math.log(n)


def TTR(text, stop_words=None):
    """Standard type-token ratio. Use for texts of similar (or truncated) length."""
    tokens = _letter_tokens(text, stop_words)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def MATTR(text, stop_words=None, window=50):
    """Moving-average TTR. Use when comparing texts of different lengths."""
    tokens = _letter_tokens(text, stop_words)
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    ttrs = [len(set(tokens[i:i + window])) / window
            for i in range(n - window + 1)]
    return sum(ttrs) / len(ttrs)


# ----------------------------------------------------------------------
# 3. spaCy helpers
# ----------------------------------------------------------------------
def count_words(word_list):
    return Counter(word_list)


def stem_token(word):
    """spaCy has already tokenized, so stem the lowercased token directly."""
    return get_stemmer().stem(str(word).lower())


def count_tokens(sent):
    """Map each POS tag to the list of stemmed tokens carrying that tag."""
    token_dict = defaultdict(list)
    for token in get_nlp_pos()(sent):
        if token.is_space:
            continue
        token_dict[token.pos_].append(stem_token(token.text))
    return dict(token_dict)


def stats(texts, batch_size=64):
    """TextDescriptives stats for a string or a list of strings (batched)."""
    single = isinstance(texts, str)
    if single:
        texts = [texts]
    out = [d._.descriptive_stats | d._.information_theory
           for d in get_nlp().pipe(texts, batch_size=batch_size)]
    return out[0] if single else out


def avg(values):
    return statistics.fmean(values) if values else float("nan")


# ----------------------------------------------------------------------
# 4. Collapse metrics
# ----------------------------------------------------------------------
def gini_coefficient(q, normalize=False):
    """Gini coefficient via the sorted-rank formula (O(m log m)).

    Higher = probability mass concentrated on few tokens.
    normalize=True rescales by m/(m-1) so the maximum is 1.
    """
    q = np.sort(np.asarray(q, dtype=np.float64))  # ascending
    m, total = q.size, q.sum()
    if m == 0 or total == 0:
        return float("nan")
    ranks = np.arange(1, m + 1)
    g = 2 * np.sum(ranks * q) / (m * total) - (m + 1) / m
    if normalize and m > 1:
        g *= m / (m - 1)
    return float(g)


def next_token_distribution_metrics(
    model, tokenizer, prompt, ntop=100, threshold=0.99, normalize_gini=False
):
    """Collapse metrics on the top-`ntop` next-token distribution of one prompt.

    Note: the Gini depends on ntop (it ignores the tail), so keep ntop fixed
    when comparing models.
    """
    q = np.asarray(
        NTP(model, tokenizer, prompt, ntop=ntop, decode=False)["probs"],
        dtype=np.float64,
    )
    max_prob = float(q.max())
    return {
        "gini": gini_coefficient(q, normalize=normalize_gini),
        "max_probability": max_prob,
        "topk_mass": float(q.sum()),  # probability covered by the top-k
        "collapsed": int(max_prob > threshold),
    }


def evaluate_next_token_metrics(
    model, tokenizer, prompts, ntop=100, threshold=0.99, normalize_gini=False
):
    """Average the collapse metrics over a list of prompts."""
    if isinstance(prompts, str):  # a bare string would be split into characters
        prompts = [prompts]
    prompts = list(prompts)
    if not prompts:
        raise ValueError("prompts must contain at least one prompt.")

    was_training = model.training
    model.eval()
    try:
        per_prompt = [
            next_token_distribution_metrics(
                model, tokenizer, p, ntop, threshold, normalize_gini
            )
            for p in prompts
        ]
    finally:
        model.train(was_training)

    return {
        "mean_gini": float(np.mean([r["gini"] for r in per_prompt])),
        "mean_max_probability": float(
            np.mean([r["max_probability"] for r in per_prompt])),
        "collapsed_percentage": float(
            100 * np.mean([r["collapsed"] for r in per_prompt])),
        "per_prompt": per_prompt,
    }


# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # In a notebook, import unsloth before transformers/torch if you use it.
    from unsloth import FastLanguageModel

    MODEL_NAME = "YOUR_MODEL_NAME"  # replace with your checkpoint
    model, tokenizer = FastLanguageModel.from_pretrained(MODEL_NAME)

    prompts = ["The capital of Italy is", "Once upon a time", "def fibonacci(n):"]
    results = evaluate_next_token_metrics(model, tokenizer, prompts)

    print(f"mean_gini:            {results['mean_gini']:.4f}")
    print(f"mean_max_probability: {results['mean_max_probability']:.4f}")
    print(f"collapsed_percentage: {results['collapsed_percentage']:.1f}%")
