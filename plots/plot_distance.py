import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).parent              # the CSV lies next to this script
df = pd.read_csv(here / "distance_values.csv")

# condition: (colour, marker, line style)
styles = {"Neutral":       ("#555555", "o", "--"),
          "Instruct":      ("#2a78d6", "s", "-"),
          "Instruct-Edit": ("#eb6834", "^", "-"),
          "Self-Critique": ("#4a3aa7", "D", "-"),
          "Rand-Critique": ("#1baf7a", "v", "-"),
          "TracedSteer":   ("#e34948", "P", ":"),
          "CAA":           ("#eda100", "X", ":")}
languages = ["English", "German"]
metrics = ["semantic", "lexical", "edit"]

fig, axes = plt.subplots(2, 3, figsize=(7, 4.5), sharex=True, sharey="col")

for row, language in enumerate(languages):
    for col, metric in enumerate(metrics):
        ax = axes[row, col]
        for name, (colour, marker, line) in styles.items():
            d = df[(df.language == language) & (df.metric == metric) & (df.condition == name)]
            ax.plot(d["round"], d.distance, color=colour, marker=marker,
                    linestyle=line, markersize=4, label=name)
        if row == 0:
            ax.set_title(metric.capitalize())
        ax.set_xticks(range(6))
    axes[row, 0].set_ylabel(language)

for ax in axes[1]:
    ax.set_xlabel("Round")
axes[0, 0].set_ylim(bottom=0)
axes[0, 1].set_ylim(bottom=0)
axes[0, 2].set_ylim(bottom=0)

fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig("distance_from_input.pdf")
