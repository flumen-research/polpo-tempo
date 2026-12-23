"""Forecast a synchronous price panel and optionally evaluate a sterling basket."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from polpo_finance import FinanceNano

ROOT = Path(__file__).resolve().parents[1]


def read_prices(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        names = [s.strip() for s in next(rows, [])]
        if not 2 <= len(names) <= 100 or not all(names) or len(set(names)) != len(names):
            raise ValueError("Use 2–100 distinct, nonempty asset headers")
        values = []
        for i, row in enumerate(rows, 2):
            if len(row) != len(names):
                raise ValueError(f"Wrong column count at row {i}")
            try:
                values.append([float(v) for v in row])
            except ValueError:
                raise ValueError(f"Missing or nonnumeric price at row {i}") from None
    if len(values) < 32:
        raise ValueError("At least 32 ordered observations required")
    x = np.asarray(values).T
    if not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError("Prices must be finite and strictly positive")
    return names, x


def report(label, ratios, weights):
    wealth = 100000 * (1 + ((ratios - 1) * weights[None, :, None]).sum(1))
    peak = np.maximum(100000, np.maximum.accumulate(wealth, axis=1))
    print(label, "terminal correlation", np.corrcoef(ratios[:, :, -1].T).round(3),
          "all down at end", (ratios[:, :, -1] < 1).all(1).mean(),
          "terminal SD", wealth[:, -1].std(),
          "median max drawdown", np.median((1 - wealth / peak).max(1)),
          "ever below 95000", (wealth.min(1) < 95000).mean())
    return wealth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "examples/example.csv")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--sterling", action="store_true")
    args = parser.parse_args()
    try:
        names, x = read_prices(args.input)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    if not 1 <= args.horizon <= 260 or args.samples < 2:
        parser.error("Use 1–260 steps and at least two draws for correlations")
    if args.sterling and names != ["SP", "NASDAQ", "Russell", "XOM"]:
        parser.error("Supply SP,NASDAQ,Russell,XOM in GBP for --sterling")
    weights = np.array([.35, .25, .1, .1]) if args.sterling else np.full(len(x), 1 / len(x))
    model = FinanceNano(ROOT / "base", ROOT / "Coupling-37.safetensors")
    start = time.perf_counter()
    paths = model.sample(x, mode="price", num_samples=args.samples,
                         horizon=args.horizon, seed=args.seed).numpy()
    print("Seconds", time.perf_counter() - start, "history", x.shape, "last", x[:, -1],
          "batch, draws, assets, steps", paths.shape)
    q = np.quantile(paths[0], [.025, .1, .25, .5, .75, .9, .975], axis=0)
    print(names, "terminal quantiles (2.5 to 97.5%)", q[:, :, -1])
    ratios = paths[0] / x[:, -1:]
    w = report("Joint", ratios, weights)
    rng = np.random.default_rng(args.seed % (2**64))
    shuffled = np.stack([rng.permutation(a) for a in ratios.transpose(1, 0, 2)], axis=1)
    control = report("Permuted", shuffled, weights)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "forecast.npz", assets=names, paths=paths,
                        quantiles=q, wealth=w, permuted_wealth=control)


if __name__ == "__main__":
    main()
