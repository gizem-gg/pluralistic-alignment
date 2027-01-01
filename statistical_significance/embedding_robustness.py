"""Robustness of the semantic-distance tests to the embedding model (round 5).

Usage (from the repo root): python embedding_robustness.py shared_results OUT_CSV

Runs the same tests with Qwen3-Embedding-0.6B (results_emb_v3) and
multilingual-e5-large (results_emb_e5_v3) and compares them.
  conditions  all 21 pairs of the seven editing conditions, averaged over dialects and
              the three open-weight models (Figure 5)
  models      all 10 pairs of the five models, averaged over dialects and the five
              prompting conditions (Figure 11)
Test: two-sided paired Wilcoxon signed-rank over 50 items per dataset.
Holm: over the pairs within each dataset (21 or 10), separately per embedding model.
diff = A - B in distance (1 - similarity to the input); negative = A stays closer.
Needs pandas, scipy and statsmodels.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

DATASETS = ["wiki_en", "news_lead", "sci_lead", "de_wiki", "massive_de", "xsid_de"]
EMBEDDERS = {"qwen3": "results_emb_v3", "e5": "results_emb_e5_v3"}
ARMS = {"A0": "Neutral", "A1": "Instruct", "A1e": "Instruct-Edit",
        "A2": "Self-Critique", "A2rand": "Rand-Critique",
        "A3f-b1.0": "TracedSteer", "A3s-b0.5": "CAA"}
PROMPTING = ["Neutral", "Instruct", "Instruct-Edit", "Self-Critique", "Rand-Critique"]
MODELS = {"gemma-3-4b-it": "Gemma-3-4B", "gpt-oss-20b": "GPT-OSS-20B",
          "Qwen3.6-35B-A3B": "Qwen3.6-35B", "gpt-5.4-mini": "GPT-5.4-mini",
          "gpt-5.6-luna": "GPT-5.6-luna"}
OPEN = ["Gemma-3-4B", "GPT-OSS-20B", "Qwen3.6-35B"]
STANDARD = ["SAE", "Standard German"]


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def compare(wide, pairs):
    assert len(wide) == 50 and wide.notna().all().all()
    rows = []
    for a, b in pairs:
        x = (wide[a] - wide[b]).to_numpy()
        rows.append({"A": a, "B": b, "mean_A": wide[a].mean(), "mean_B": wide[b].mean(),
                     "diff": x.mean(), "r": rank_biserial(x),
                     "p_raw": 1.0 if (x == 0).all() else wilcoxon(x).pvalue})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out.p_raw, method="holm")[1]
    out["significant"] = out.p_holm < 0.05
    return out


root, out = Path(sys.argv[1]), Path(sys.argv[2])
results = {}
for name, folder in EMBEDDERS.items():
    parts = []
    for d in DATASETS:
        df = pd.read_csv(root / folder / d / "per_chain.csv.gz")
        df = df[(df.t == 5) & df.arm.isin(ARMS) & df.model.isin(MODELS) & ~df.variety.isin(STANDARD)]
        df = df.assign(distance=1 - df.similarity_to_round0, condition=df.arm.map(ARMS),
                       model=df.model.map(MODELS))
        c = (df[df.model.isin(OPEN)].groupby(["item_id", "condition"]).distance.mean().unstack())
        m = (df[df.condition.isin(PROMPTING)].groupby(["item_id", "model"]).distance.mean().unstack())
        pairs_c = [(a, b) for b, a in combinations(ARMS.values(), 2)]
        pairs_m = list(combinations(MODELS.values(), 2))
        parts.append(compare(c, pairs_c).assign(comparison="conditions", dataset=d))
        parts.append(compare(m, pairs_m).assign(comparison="models", dataset=d))
    results[name] = pd.concat(parts)

key = ["comparison", "dataset", "A", "B"]
both = results["qwen3"].merge(results["e5"], on=key, suffixes=("_qwen3", "_e5"), validate="1:1")
both = both[key + [c for c in both.columns if c not in key]]
both["sign_differs"] = both.diff_qwen3 * both.diff_e5 < 0
both.to_csv(out, index=False)

for comparison, g in both.groupby("comparison"):
    s = g[g.significant_qwen3]
    print(f"{comparison}: {len(g)} tests, {len(s)} significant with Qwen3, "
          f"{s.significant_e5.sum()} of these with e5, "
          f"{s.sign_differs.sum()} change sign, "
          f"{(s.sign_differs & s.significant_e5).sum()} significant in the opposite direction")
