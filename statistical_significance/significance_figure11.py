"""Paired tests between the five models in Figure 11 (distance from input).

Usage: python significance_figure11.py CHAINS_DIR RESULTS_DIR PLOTTED_CSV OUT_CSV
CHAINS_DIR   one folder per dataset (massive_de, xsid_de from v5_german; the others from v3)
RESULTS_DIR  shared_results/results_emb_v3
PLOTTED_CSV  plots/distance_values_models.csv (the plotted values are reproduced first)

Unit: item (50 per dataset); distances averaged over dialects and the five prompting conditions.
Two-sided Wilcoxon signed-rank, all 10 model pairs, Holm per dataset, metric and round.
Rows with condition != "all" repeat the tests within one condition (Holm within that condition).
Effect size: matched-pairs rank-biserial r; diff = A - B, so positive = A moves further.
Needs pandas, scipy, statsmodels and rapidfuzz.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

LANG = {"English": ["wiki_en", "news_lead", "sci_lead"],
        "German": ["de_wiki", "massive_de", "xsid_de"]}
ARMS = {"A0": "Neutral", "A1": "Instruct", "A1e": "Instruct-Edit",
        "A2": "Self-Critique", "A2rand": "Rand-Critique"}
MODELS = {"gemma-3-4b-it": "Gemma-3-4B", "gpt-oss-20b": "GPT-OSS-20B",
          "Qwen3.6-35B-A3B": "Qwen3.6-35B", "gpt-5.4-mini": "GPT-5.4-mini",
          "gpt-5.6-luna": "GPT-5.6-luna"}
STANDARD = ["SAE", "Standard German"]
METRICS = ["semantic", "lexical", "edit"]
KEY = ["item_id", "variety", "model", "arm", "t"]


def surface(folder):
    rows, first = [], {}
    for r in map(json.loads, open(folder / "sources.jsonl")):
        first[r["item_id"], r["variety"]] = r["text"].lower().split()
    for path in folder.glob("*/*.jsonl"):
        for r in map(json.loads, open(path)):
            if r["arm"] not in ARMS or r["model"] not in MODELS or r["t"] == 0:
                continue
            a, b = first[r["item_id"], r["variety"]], r["text"].lower().split()
            u = set(a) | set(b)
            rows.append([r[k] for k in KEY] + [
                1 - (len(set(a) & set(b)) / len(u) if u else 1.0),
                1 - Levenshtein.normalized_similarity(a, b)])
    return pd.DataFrame(rows, columns=[*KEY, "lexical", "edit"])


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


chains, results, plotted, out = map(Path, sys.argv[1:5])
parts = []
for lang, names in LANG.items():
    for d in names:
        p = pd.read_csv(results / d / "per_chain.csv.gz")
        p = p[p.arm.isin(ARMS) & p.model.isin(MODELS) & (p.t > 0) & ~p.variety.isin(STANDARD)]
        p = p.assign(semantic=1 - p.similarity_to_round0)[[*KEY, "semantic"]]
        p = p.merge(surface(chains / d), on=KEY, how="left", validate="1:1")
        parts.append(p.assign(language=lang, dataset=d, condition=p.arm.map(ARMS), model=p.model.map(MODELS)))
df = pd.concat(parts)
assert df[METRICS].notna().all().all()

line = (df.groupby(["language", "model", "dataset", "condition", "t", "variety"])[METRICS].mean()
        .groupby(["language", "model", "dataset", "condition", "t"]).mean()
        .groupby(["language", "model", "t"]).mean().stack().rename("mine"))
line.index.names = ["language", "model", "round", "metric"]
ref = pd.read_csv(plotted).query("round > 0")
chk = ref.merge(line.reset_index(), on=["language", "model", "round", "metric"], how="left")
assert chk.mine.notna().all()
print("values compared:", len(chk), " largest gap to figure:", (chk.distance - chk.mine).abs().max())

rows = []
for cond in ["all", *ARMS.values()]:
    sub = df if cond == "all" else df[df.condition == cond]
    item = sub.groupby(["dataset", "t", "item_id", "model"])[METRICS].mean()
    for lang, names in LANG.items():
        for d in names:
            for t in range(1, 6):
                for m in METRICS:
                    w = item.loc[d, t][m].unstack("model")
                    assert len(w) == 50 and w.notna().all().all(), (cond, d, t, m)
                    fam = []
                    for a, b in combinations(MODELS.values(), 2):
                        x = (w[a] - w[b]).to_numpy()
                        fam.append({"condition": cond, "language": lang, "dataset": d, "metric": m,
                                    "round": t, "A": a, "B": b, "n_items": len(x),
                                    "mean_A": w[a].mean(), "mean_B": w[b].mean(), "diff": x.mean(),
                                    "rank_biserial": rank_biserial(x), "n_A_higher": int((x > 0).sum()),
                                    "n_A_lower": int((x < 0).sum()),
                                    "p_raw": 1.0 if (x == 0).all() else wilcoxon(x).pvalue})
                    for r, p in zip(fam, multipletests([r["p_raw"] for r in fam], method="holm")[1]):
                        rows.append({**r, "p_holm": p, "significant": p < 0.05})
res = pd.DataFrame(rows)
res["direction_conflict"] = res.significant & (res["diff"] * res.rank_biserial < 0)
res.to_csv(out, index=False)
r5 = res[(res.condition == "all") & (res["round"] == 5)]
print("round 5:", len(r5), "tests,", r5.significant.sum(), "significant,",
      r5.direction_conflict.sum(), "direction conflicts")
