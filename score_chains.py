"""Score the editing chains (<dataset>/<model>/<Condition>.jsonl) with the repo's metrics.

    PYTHONPATH=src python scripts/score_chains.py CHAINS_DIR OUT_DIR [--embeddings] [--nli]

One folder of outputs per dataset. Without flags only the rule- and word-based
metrics run (CPU). Per-condition means use only the (item, variety) pairs that
every condition of that model has.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from pluralistic_alignment.analysis.stats import aggregate_with_ci, paired_arm_differences
from pluralistic_alignment.data.variants import iter_jsonl, load_markers
from pluralistic_alignment.metrics.consecutive import compute_step_similarity
from pluralistic_alignment.metrics.diversity import (
    compute_convergence,
    compute_lexical_convergence,
)
from pluralistic_alignment.metrics.lexical import compute_lexical_diversity
from pluralistic_alignment.metrics.variety.markers import compute_retention
from pluralistic_alignment.schema import ChainKey

ID = ["block", "item_id", "variety", "model", "arm"]
CHAIN_COLS = ["block", "variety", "model", "arm", "t"]
SEED_COLS = ["block", "model", "arm", "t"]
PAIRED = ["retention", "similarity_to_round0", "nli_original_retained"]


def load(dataset: Path):
    """Chains, round-0 texts, markers and the control variety of one dataset."""
    block = dataset.name
    sources = list(iter_jsonl(dataset / "sources.jsonl"))
    control = next(r["variety"] for r in sources if r["is_control"])
    t0 = {(block, r["item_id"], r["variety"]): r["text"] for r in sources}
    markers = load_markers(
        dataset / "sources.jsonl", control_variety=control, default_block=block
    )
    by_chain: dict[ChainKey, dict[int, str]] = defaultdict(dict)
    for path in sorted(dataset.glob("*/*.jsonl")):
        for r in iter_jsonl(path):
            key = ChainKey(block, r["item_id"], r["variety"], r["model"], r["arm"])
            if r["t"] in by_chain[key]:
                raise ValueError(f"duplicate round in {path}: {key} t={r['t']}")
            by_chain[key][r["t"]] = r["text"]
    chains = {}
    for key, rounds in by_chain.items():
        if sorted(rounds) != list(range(6)):
            raise ValueError(f"incomplete chain {key}: {sorted(rounds)}")
        if rounds[0] != t0[key.variant]:
            raise ValueError(f"round 0 differs from sources.jsonl: {key}")
        chains[key] = [rounds[t] for t in range(6)]
    # keep only (item, variety) pairs present in every condition of the model
    arms, pairs = defaultdict(set), defaultdict(set)
    for key in chains:
        arms[key.model].add(key.arm)
        pairs[(key.model, key.item_id, key.variety)].add(key.arm)
    common = {k: v for k, v in chains.items()
              if pairs[(k.model, k.item_id, k.variety)] == arms[k.model]}
    print(f"{block}: {len(chains)} chains, {len(chains) - len(common)} left out "
          "(not present in every condition)", flush=True)
    return common, t0, markers, control


class Cached:
    """Score each distinct input once (many rounds repeat a text unchanged)."""

    def __init__(self, fn):
        self.fn, self.cache = fn, {}

    def __call__(self, inputs):
        new = [x for x in dict.fromkeys(inputs) if x not in self.cache]
        if new:
            self.cache.update(zip(new, self.fn(new), strict=True))
        return [self.cache[x] for x in inputs]


def score(dataset: Path, out: Path, embedder=None, nli=None) -> None:
    """Write per_chain, results and paired-comparison files for one dataset."""
    chains, t0, markers, control = load(dataset)
    retention, _ = compute_retention(chains, markers, t0, control_variety=control)
    if embedder is None:
        dummy = {k: np.zeros((6, 1), dtype=np.float32) for k in chains}
        step = compute_step_similarity(chains, dummy).drop(
            columns="step_semantic_similarity")
    else:
        from pluralistic_alignment.metrics.semantic import (
            compute_embeddings,
            compute_round0_similarity,
            compute_semantic_preservation,
        )
        embeddings = compute_embeddings(chains, embedder)
        step = compute_step_similarity(chains, embeddings)
    per_chain = [retention, step, compute_lexical_diversity(chains)]
    seed_level = [compute_lexical_convergence(chains, control_variety=control)]
    if embedder is not None:
        seeds = {(b, i): text for (b, i, v), text in t0.items() if v == control}
        per_chain += [
            compute_round0_similarity(embeddings),
            compute_semantic_preservation(embeddings, seeds, embedder),
        ]
        seed_level.append(compute_convergence(embeddings, control_variety=control))
    if nli is not None:
        from pluralistic_alignment.metrics.nli import compute_nli_preservation

        per_chain.append(compute_nli_preservation(chains, nli))

    table = pd.DataFrame([{**k.fields(), "t": t} for k in chains for t in range(6)])
    for frame in per_chain:
        if not frame.empty:
            table = table.merge(frame, on=[*ID, "t"], how="left", validate="1:1")

    parts = []
    for col in table.columns.difference([*ID, "t"]):
        agg = aggregate_with_ci(table[[*CHAIN_COLS, col]].astype({col: float}),
                                col, CHAIN_COLS)
        parts.append(agg.rename(columns=lambda c, col=col: c.removeprefix(f"{col}_"))
                     .assign(metric=col))
    renames = {"similarity_to_sae_chain": "convergence_to_sae",
               "jaccard_to_sae_chain": "lexical_convergence_to_sae",
               "pairwise_variety_similarity": "convergence",
               "pairwise_variety_jaccard": "lexical_convergence"}
    for frame in seed_level:
        for col in [c for c in frame.columns if c in renames]:
            agg = aggregate_with_ci(frame.astype({col: float}), col, SEED_COLS)
            if not agg.empty:
                parts.append(agg.rename(columns=lambda c, col=col: c.removeprefix(f"{col}_"))
                             .assign(metric=renames[col], variety="all"))

    paired = []
    arms = sorted(table["arm"].unique())
    for metric in [m for m in PAIRED if m in table]:
        values = table.drop(columns="retention", errors="ignore") \
            if metric != "retention" else table
        values = values.rename(columns={metric: "retention"})
        for base in ("A0", "A1"):
            for arm in arms:
                if arm == base or (base == "A1" and arm == "A0"):
                    continue
                diff = paired_arm_differences(values, base, arm)
                if diff.empty:
                    continue
                diff = diff.rename(columns={f"mean_{base}": "mean_baseline",
                                            f"mean_{arm}": "mean_condition"})
                paired.append(diff.assign(metric=metric))

    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_chain.csv.gz", index=False)
    pd.concat(parts, ignore_index=True).to_csv(out / "results.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(out / "arm_comparison.csv", index=False)


def main() -> None:
    """Score every dataset folder; finished ones are skipped."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chains_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--embeddings", action="store_true")
    p.add_argument("--nli", action="store_true")
    p.add_argument("--datasets", nargs="*")
    args = p.parse_args()
    names = args.datasets or sorted(
        d.name for d in args.chains_dir.iterdir() if (d / "sources.jsonl").exists())
    for name in names:
        out = args.out_dir / name
        if (out / "arm_comparison.csv").exists():
            print(f"{name}: already done, skipping")
            continue
        embedder = nli = None
        if args.embeddings:
            from pluralistic_alignment.metrics.semantic import load_embedder

            embedder = load_embedder()
        if args.nli:
            from pluralistic_alignment.metrics.nli import CrossEncoderNLI

            nli = CrossEncoderNLI()
            nli.predict = Cached(nli.predict)
        score(args.chains_dir / name, out, embedder, nli)
    (args.out_dir / "run.json").write_text(json.dumps(
        {"embeddings": args.embeddings, "nli": args.nli, "datasets": names}, indent=2))


if __name__ == "__main__":
    main()
