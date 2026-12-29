"""Paired Wilcoxon tests for the distance-from-input figure (round 5).

Usage: python significance_distance.py CHAINS_DIR RESULTS_DIR PLOTTED_CSV OUT_CSV
CHAINS_DIR   one folder per dataset (massive_de, xsid_de from v5_german; the others from v3)
RESULTS_DIR  shared_results/results_emb_v3
Unit: item. Each item's distance is averaged over dialects and the three
open-weight models. All 10 pairs of the five prompting conditions; two-sided
Wilcoxon signed-rank test over the 50 items, Holm per dataset and metric.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

chains, results, plotted, out = map(Path, sys.argv[1:5])
LANG = {"English": ["wiki_en", "news_lead", "sci_lead"],
        "German": ["de_wiki", "massive_de", "xsid_de"]}
ARMS = {"A0": "Neutral", "A1": "Instruct", "A1e": "Instruct-Edit",
        "A2": "Self-Critique", "A2rand": "Rand-Critique",
        "A3f-b1.0": "TracedSteer", "A3s-b0.5": "CAA"}
MODELS = ["gemma-3-4b-it", "gpt-oss-20b", "Qwen3.6-35B-A3B"]
STANDARD = ["SAE", "Standard German"]
METRICS = ["semantic", "lexical", "edit"]
PROMPTING = ["Neutral", "Instruct", "Instruct-Edit", "Self-Critique", "Rand-Critique"]
KEY = ["item_id", "variety", "model", "arm", "t"]


def surface(dataset):
    rows, first = [], {}
    for r in map(json.loads, open(chains / dataset / "sources.jsonl")):
        first[r["item_id"], r["variety"]] = r["text"].lower().split()
    for path in (chains / dataset).glob("*/*.jsonl"):
        for r in map(json.loads, open(path)):
            if r["arm"] not in ARMS or r["model"] not in MODELS or r["t"] == 0:
                continue
            a, b = first[r["item_id"], r["variety"]], r["text"].lower().split()
            u = set(a) | set(b)
            rows.append([r[k] for k in KEY] + [
                1 - (len(set(a) & set(b)) / len(u) if u else 1.0),
                1 - Levenshtein.normalized_similarity(a, b)])
    return pd.DataFrame(rows, columns=[*KEY, "lexical", "edit"])


parts = []
for lang, names in LANG.items():
    for d in names:
        p = pd.read_csv(results / d / "per_chain.csv.gz")
        p = p[p.arm.isin(ARMS) & p.model.isin(MODELS) & (p.t > 0)
              & ~p.variety.isin(STANDARD)]
        p = p.assign(semantic=1 - p.similarity_to_round0)[[*KEY, "semantic"]]
        parts.append(p.merge(surface(d), on=KEY, how="left", validate="1:1")
                     .assign(language=lang, dataset=d))
df = pd.concat(parts)
df["condition"] = df.arm.map(ARMS)

# reproduce the plotted values before testing anything
cell = df.groupby(["language", "condition", "dataset", "model", "t", "variety"])[METRICS].mean()
line = cell.groupby(["language", "condition", "dataset", "model", "t"]).mean()
line = line.groupby(["language", "condition", "t"]).mean().stack().rename("mine")
line.index.names = ["language", "condition", "round", "metric"]
ref = pd.read_csv(plotted).query("round > 0")
chk = ref.merge(line.reset_index(), on=["language", "condition", "round", "metric"], how="left")
chk["gap"] = (chk.distance - chk.mine).abs()
print("largest gap between plotted and recomputed values:")
print(chk.groupby(["language", "metric"]).gap.max().unstack().to_string())

r5 = df[(df.t == 5) & df.condition.isin(PROMPTING)]
item = r5.groupby(["language", "dataset", "item_id", "condition"])[METRICS].mean()
rows = []
for lang, names in LANG.items():
    for d in names:
        for m in METRICS:
            wide = item.loc[lang, d][m].unstack("condition")
            if wide.isna().any().any():
                print("SKIPPED (raw texts missing):", d, m)
                continue
            family = []
            for b, a in combinations(PROMPTING, 2):
                x = wide[a] - wide[b]
                family.append(dict(language=lang, dataset=d, metric=m, A=a, B=b,
                                   n_items=len(x), mean_A=wide[a].mean(), mean_B=wide[b].mean(),
                                   diff=x.mean(), p_raw=wilcoxon(x).pvalue))
            for r, p in zip(family, multipletests([r["p_raw"] for r in family], method="holm")[1]):
                rows.append({**r, "p_holm": p, "significant": p < 0.05})
res = pd.DataFrame(rows)
res.to_csv(out, index=False)
print(len(res), "tests,", res.significant.sum(), "significant")
res["cell"] = res.apply(lambda r: f"{r['diff']:+.3f}" + ("*" if r.significant else " ns") , axis=1)
pd.set_option("display.width", 250)
print(res.assign(pair=res.A + " - " + res.B).pivot(index=["metric", "pair"], columns="dataset", values="cell").to_string())
print("largest Holm p among significant vs-Neutral:", res[(res.B == "Neutral") & res.significant].p_holm.max())
print(res[~res.significant][["dataset", "metric", "A", "B", "diff", "p_raw", "p_holm"]].to_string())
