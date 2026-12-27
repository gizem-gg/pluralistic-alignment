import pandas as pd
import matplotlib.pyplot as plt

folder = "shared_results/results_emb_v3"
languages = {"English": ["wiki_en", "news_lead", "sci_lead"],
             "German": ["de_wiki", "massive_de", "xsid_de"]}
models = ["gemma-3-4b-it", "gpt-oss-20b", "Qwen3.6-35B-A3B"]
conditions = {"A0": "Neutral", "A1": "Instruct", "A1e": "Instruct-Edit",
              "A2": "Self-Critique", "A2rand": "Rand-Critique",
              "A3f-b1.0": "TracedSteer", "A3s-b0.5": "CAA"}

fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)

for ax, (language, datasets) in zip(axes, languages.items()):
    df = pd.concat(pd.read_csv(f"{folder}/{d}/results.csv").assign(dataset=d) for d in datasets)
    df = df[(df.metric == "similarity_to_round0") & df.model.isin(models)]
    df = df[~df.variety.isin(["SAE", "Standard German", "all"])]   # dialects only

    for code, name in conditions.items():
        similarity = df[(df.arm == code) & (df.t >= 1)].groupby("t")["mean"].mean()
        distance = [0] + list(1 - similarity)      # round 0 is the input itself
        ax.plot(range(6), distance, marker="o", markersize=3, label=name)

    ax.set_title(language)
    ax.set_xlabel("Round")

axes[0].set_ylabel("Distance from input")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.83))
fig.savefig("distance_semantic.pdf")
