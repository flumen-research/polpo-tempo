"""Plot the reported lead-260 pooled coverage, with no evaluation data."""
from pathlib import Path

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
for i, (name, values, color) in enumerate([
    ("Hybrid", [77.887, 91.511], "#142e48"),
    ("Coupling", [78.248, 91.759], "#007f78"),
]):
    y = [1.15 - .3*i, .15 - .3*i]
    ax.scatter(values, y, s=75, label=name, color=color)
    for x, row in zip(values, y):
        ax.text(x-.45, row, f"{x:.2f}%", ha="right", va="center", color=color)
for row, target in enumerate([95, 80]):
    ax.vlines(target, row-.34, row+.34, ls="--", color="#b54321")
ax.set_yticks([0, 1], ["95% target", "80% target"])
ax.set_xlim(73, 97)
ax.set_title("Synthetic coverage at lead 260", loc="left", weight="bold", color="#142e48")
ax.set_xlabel("Pooled coverage (%)   ·   dashed line marks nominal level")
ax.legend(ncol=2, frameon=False, loc="upper right")
ax.spines[["top", "left", "right"]].set_visible(False)
fig.savefig(Path(__file__).resolve().parents[1] / "assets/coverage.png", dpi=160)
