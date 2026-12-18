"""Per-class distribution of each reaction type's share of a post's reactions.

Run from the repository root: python figures/reaction_shares.py
Writes figures/reaction_shares.pdf and figures/reaction_shares.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REACTIONS = ["like", "haha", "angry", "sad", "love", "wow"]
CLASSES = [("Real", "real_news.json", "#257de0"), ("Fake", "fake_news.json", "#f47230")]
INK = "#191919"
MUTED = "#666666"


def shares(path):
    posts = json.loads(path.read_text(encoding="utf-8"))
    counts = np.array(
        [[(p.get("reactions") or {}).get(r, 0) or 0 for r in REACTIONS] for p in posts], float
    )
    totals = counts.sum(axis=1)
    keep = totals > 0
    return counts[keep] / totals[keep, None]


data = {name: shares(Path("dataset/json") / file) for name, file, _ in CLASSES}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED})
fig, ax = plt.subplots(figsize=(3.5, 2.4))

positions = np.arange(len(REACTIONS))
width = 0.36
for offset, (name, _, color) in zip((-0.2, 0.2), CLASSES):
    ax.boxplot(
        [data[name][:, i] for i in range(len(REACTIONS))],
        positions=positions + offset,
        widths=width,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": color, "edgecolor": INK, "linewidth": 0.6},
        medianprops={"color": INK, "linewidth": 1.2},
        whiskerprops={"color": INK, "linewidth": 0.6},
        capprops={"color": INK, "linewidth": 0.6},
    )
    ax.plot([], [], "s", color=color, markeredgecolor=INK, markeredgewidth=0.6,
            label=f"{name} (n = {len(data[name]):,})")

ax.set_xticks(positions, REACTIONS)
ax.set_ylabel("Share of the post's reactions")
ax.set_ylim(0, 1)
ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.5)
ax.set_axisbelow(True)
ax.tick_params(colors=INK, length=2)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper right")

fig.tight_layout(pad=0.3)
out = Path("figures")
fig.savefig(out / "reaction_shares.pdf")
fig.savefig(out / "reaction_shares.png", dpi=300)
