"""One CPU forecast for the three synthetic prices."""
from pathlib import Path
from time import perf_counter

import numpy as np
from polpo_finance import FinanceNano

root = Path(__file__).resolve().parents[1]
x = np.loadtxt(root / "history.csv", delimiter=",").T
model = FinanceNano(root / "base", root / "Coupling-37.safetensors")
print("History [variables, steps]", x.shape, "last three observations", x[:, -3:])
start = perf_counter()
y = model.sample(x, mode="price", horizon=21, num_samples=2048, seed=37)
print("CPU seconds", perf_counter() - start, "[batch, draws, variables, leads]", tuple(y.shape))
print("Terminal 10th percentile, median and 90th percentile by asset")
print(np.quantile(y[0, :, :, -1].numpy(), [.1, .5, .9], axis=0).T)
