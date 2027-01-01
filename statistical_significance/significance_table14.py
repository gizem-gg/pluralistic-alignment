"""Recompute Table 14 (meaning preservation) and its significance arrows.

Usage (from the repo root):
    python significance_table14.py shared_results OUT_DIR [table14_printed.txt]

Reads   shared_results/results_emb_v3 (Sim_0) and results_nli_v3 (Sup, Con, Ret, Con).
Writes  OUT_DIR/table14_values.csv  unrounded cell means
        OUT_DIR/table14_tests.csv   all tests with raw and Holm-corrected p-values
The optional third argument is the printed table (62 rows x 18 cells, ^/v = arrows);
if given, every cell and arrow is compared with the recomputed one.

Unit: item. Each item's score at t=5 is averaged over the dialects.
Test: two-sided paired Wilcoxon signed-rank over the 50 items.
Holm: over the 21 comparisons per dataset and metric
      (3 prompting comparisons x 5 models + 2 steering methods x 3 open-weight models).
Needs pandas, scipy and statsmodels.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

GROUPS = [["wiki_en", "news_lead", "sci_lead"], ["de_wiki", "massive_de", "xsid_de"]]
MODELS = ["gemma-3-4b-it", "gpt-oss-20b", "Qwen3.6-35B-A3B", "gpt-5.4-mini", "gpt-5.6-luna"]
ARMS = {"A0": "Neutral", "A1": "Instruct", "A1e": "Instruct-Edit",
        "A2": "Self-Critique", "A2rand": "Rand-Critique",
        "A3f-b1.0": "TracedSteer", "A3s-b0.5": "CAA"}
STANDARD = ["SAE", "Standard German"]  # keep dialect chains only
KEY = ["item_id", "variety", "model", "arm", "t"]
NLI = {"nli_edit_supported": "sup", "nli_edit_contradicted": "con_edit",
       "nli_original_retained": "ret", "nli_original_contradicted": "con_orig"}
COLUMNS = ["sim_t1", "sim", "sup", "con_edit", "ret", "con_orig"]  # order in the table
TESTED = ["sim", "ret"]


def reference(arm, dataset):
    """Arm that `arm` is tested against, or None."""
    if arm.startswith("A3"):  # steering: beta=0 run where it exists, else Instruct
        return "A3-0" if dataset in ("massive_de", "xsid_de") else "A1"
    return {"A1": "A0", "A1e": "A1", "A2": "A2rand"}.get(arm)


def load(root, dataset):
    emb = pd.read_csv(root / "results_emb_v3" / dataset / "per_chain.csv.gz")
    nli = pd.read_csv(root / "results_nli_v3" / dataset / "per_chain.csv.gz")
    df = emb[[*KEY, "similarity_to_round0"]].merge(nli[[*KEY, *NLI]], on=KEY, validate="1:1")
    df = df[~df.variety.isin(STANDARD)].rename(columns={"similarity_to_round0": "sim", **NLI})
    df[["sim", *NLI.values()]] *= 100
    return df


def analyse(root):
    values, tests = [], []
    for d in sum(GROUPS, []):
        df = load(root, d)
        last = df[df.t == 5]
        item = last.groupby(["model", "arm", "item_id"])[TESTED].mean()
        for m in MODELS:
            for a in ARMS:
                rows = last[(last.model == m) & (last.arm == a)]
                if rows.empty:  # no steering for the GPT-5 models
                    continue
                first = df[(df.t == 1) & (df.model == m) & (df.arm == a)]
                values.append({"dataset": d, "model": m, "arm": a, "condition": ARMS[a],
                               "sim_t1": first.sim.mean(), **rows[COLUMNS[1:]].mean()})
                ref = reference(a, d)
                if ref is None:
                    continue
                for metric in TESTED:
                    x, y = item.loc[m, a][metric], item.loc[m, ref][metric]
                    diff = x - y
                    assert len(diff) == 50 and diff.notna().all(), (d, m, a, metric)
                    p = 1.0 if (diff == 0).all() else wilcoxon(diff).pvalue
                    tests.append({"dataset": d, "metric": metric, "model": m, "arm": a,
                                  "condition": ARMS[a], "reference": ARMS.get(ref, "beta=0"),
                                  "n_items": len(diff), "mean": x.mean(), "mean_reference": y.mean(),
                                  "diff": diff.mean(), "p_raw": p})
    values, tests = pd.DataFrame(values), pd.DataFrame(tests)
    family = tests.groupby(["dataset", "metric"]).p_raw
    assert (family.size() == 21).all()
    tests["p_holm"] = family.transform(lambda p: multipletests(p, method="holm")[1])
    tests["arrow"] = ""
    tests.loc[(tests.p_holm < 0.05) & (tests["diff"] > 0), "arrow"] = "^"
    tests.loc[(tests.p_holm < 0.05) & (tests["diff"] < 0), "arrow"] = "v"
    return values, tests


def check(values, tests, printed):
    """Compare the printed table with the recomputed cells and arrows."""
    val = values.set_index(["dataset", "model", "arm"])
    arrow = tests.set_index(["dataset", "model", "arm", "metric"]).arrow.to_dict()
    lines = printed.read_text().split("\n")
    lines = [line.split() for line in lines if line.strip()]
    keys = [(g, m, a) for g in GROUPS for m in MODELS for a in ARMS if (g[0], m, a) in val.index]
    assert len(lines) == len(keys), (len(lines), len(keys))
    cells = bad_cells = bad_arrows = 0
    for (group, m, a), line in zip(keys, lines):
        assert len(line) == 18, line
        for i, d in enumerate(group):
            for col, text in zip(COLUMNS, line[6 * i:6 * i + 6]):
                cells += 1
                number, mark = int(text.rstrip("^v")), text.lstrip("0123456789")
                if abs(number - val.loc[(d, m, a), col]) > 0.5001:
                    bad_cells += 1
                    print("VALUE", d, m, ARMS[a], col, "printed", number,
                          "recomputed", round(val.loc[(d, m, a), col], 2))
                if mark != arrow.get((d, m, a, col), ""):
                    bad_arrows += 1
                    print("ARROW", d, m, ARMS[a], col, "printed", repr(mark),
                          "recomputed", repr(arrow.get((d, m, a, col), "")))
    print(f"checked {cells} cells and {len(tests)} tests: "
          f"{bad_cells} wrong values, {bad_arrows} wrong arrows")


if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    values, tests = analyse(root)
    values.to_csv(out / "table14_values.csv", index=False)
    tests.to_csv(out / "table14_tests.csv", index=False)
    sig = tests[tests.arrow != ""]
    print("significant:", sig.groupby("metric").size().to_dict(), "of", len(tests), "tests")
    print("significant Sim_0 differences below 1 point:",
          int((sig[sig.metric == "sim"]["diff"].abs() < 1).sum()))
    if len(sys.argv) > 3:
        check(values, tests, Path(sys.argv[3]))
