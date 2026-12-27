"""Plot round-to-round change (1 - similarity between x_{t-1} and x_t).

Usage (from the repo root):
    python plot_round_to_round.py shared_results/results_emb_v3
Writes round_to_round_change.pdf and .png to the current folder.
Needs pandas and matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "shared_results/results_emb_v3")

LANGUAGES = {"English": ["wiki_en", "news_lead", "sci_lead"],
             "German": ["de_wiki", "massive_de", "xsid_de"]}
METRICS = [("step_semantic_similarity", "Semantic"),
           ("step_jaccard", "Lexical"),
           ("step_edit_similarity", "Edit")]
# code, label, colour, marker, line style
CONDITIONS = [("A0", "Neutral", "#555555", "o", "--"),
              ("A1", "Instruct", "#2a78d6", "s", "-"),
              ("A1e", "Instruct-Edit", "#eb6834", "^", "-"),
              ("A2", "Self-Critique", "#4a3aa7", "D", "-"),
              ("A2rand", "Rand-Critique", "#1baf7a", "v", "-"),
              ("A3f-b1.0", "TracedSteer", "#e34948", "P", ":"),
              ("A3s-b0.5", "CAA", "#eda100", "X", ":")]
# Open-weight models only, so that all seven lines average over the same models
# (the steering methods do not exist for the GPT-5 models).
MODELS = ["gemma-3-4b-it", "gpt-oss-20b", "Qwen3.6-35B-A3B"]
STANDARD = ["SAE", "Standard German", "all"]   # keep dialect chains only

plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.3), sharex=True, sharey="col")

for row, (language, datasets) in enumerate(LANGUAGES.items()):
    res = pd.concat([pd.read_csv(RESULTS / d / "results.csv").assign(dataset=d)
                     for d in datasets])
    res = res[~res.variety.isin(STANDARD) & res.model.isin(MODELS) & (res.t >= 1)]
    for col, (metric, title) in enumerate(METRICS):
        ax = axes[row, col]
        for code, label, colour, marker, style in CONDITIONS:
            x = res[(res.metric == metric) & (res.arm == code)]
            n = x.groupby(["dataset", "model"]).ngroups
            assert n == len(datasets) * len(MODELS), (language, metric, label, n)
            # average over dialects first, then over datasets and models
            per_run = x.groupby(["dataset", "model", "t"])["mean"].mean()
            change = 1 - per_run.groupby("t").mean()
            ax.plot(change.index, change.values, color=colour, marker=marker,
                    linestyle=style, linewidth=1.4, markersize=3.8, label=label)
        if row == 0:
            ax.set_title(title, fontsize=8.5)
        ax.set_xticks(range(1, 6))
        ax.grid(axis="y", linewidth=0.4, color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)
    axes[row, 0].set_ylabel(f"{language}")

for ax in axes[1]:
    ax.set_xlabel("Round $t$")
for ax in axes[0]:
    ax.set_ylim(bottom=0)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
           handlelength=2.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.89))
fig.savefig("round_to_round_change.pdf")
fig.savefig("round_to_round_change.png", dpi=200)
print("saved round_to_round_change.pdf and .png")

