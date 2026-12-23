"""Regenerate the three-asset forecast and wealth panels."""

import matplotlib.pyplot as plt
import numpy as np
from forecast_csv import ROOT, read_prices
from polpo_finance import FinanceNano

names, x = read_prices(ROOT / "examples/example.csv")
model = FinanceNano(ROOT / "base", ROOT / "Coupling-37.safetensors")
p = model.sample(x, mode="price", seed=37, num_samples=2048)[0].numpy()
past = np.vstack([x, 100 * (x / x[:, -1:]).mean(0)])
future = np.concatenate([p, 100 * (p / x[:, -1:]).mean(1, keepdims=True)], axis=1)
fig, axes = plt.subplots(4, 1, figsize=(8, 10), layout="constrained")
navy, teal, coral = "#142e48", "#007f78", "#b54321"
for i, ax in enumerate(axes):
    y = np.column_stack([np.full(len(p), past[i, -1]), future[:, i]])
    t = np.arange(22)
    ax.plot(range(-39, 1), past[i, -40:], color=navy, lw=1.6)
    for q, color in zip([.025, .1, .25], ["#d9f2ef", "#99dbd4", "#53b7b0"]):
        ax.fill_between(t, *np.quantile(y, [q, 1-q], axis=0), color=color,
                        label=f"{1-2*q:.0%}")
    ax.plot(t, y[:6].T, color=navy, lw=.7, alpha=.45)
    ax.plot(t, np.median(y, 0), color=coral, lw=2, label="Median")
    ax.axvline(0, color=navy, ls=":")
    ax.set_title("Synthetic price " + names[i] if i < 3 else "Equal-weight wealth · thousands",
                 loc="left", weight="bold", color=navy)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
    if i == 3:
        ax.axhline(95, color=coral, ls="--", lw=1)
axes[0].legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
axes[-1].set_xlabel("Steps from forecast origin  ·  6 of 2,048 paths shown")
fig.savefig(ROOT / "assets/fans.png", dpi=155)
