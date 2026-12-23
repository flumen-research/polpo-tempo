"""Run after installing the package from this repository."""
from pathlib import Path
import numpy as np
import torch
from polpo_finance import FinanceNano

root = Path(__file__).resolve().parent

def forecast():
    model = FinanceNano(root / "base", root / "Coupling-37.safetensors")
    x = np.loadtxt(root / "history.csv", delimiter=",").T
    paths = model.sample(x, mode="price", horizon=21, num_samples=2048, seed=37)
    assert paths.shape == (1, 2048, 3, 21)
    wealth = 100_000 * (paths[0].numpy() / x[:, -1:]).mean(axis=1)
    return x, paths[0].numpy(), wealth

if __name__ == "__main__":
    torch.set_num_threads(1)
    _, _, wealth = forecast()
    print("Terminal wealth (5%, 50%, 95%)", np.quantile(wealth[:, -1], [.05, .5, .95]).round(2))
    print("Chance of falling below 95,000 by step 21", (wealth.min(1) < 95_000).mean())
