![Flumen Research · POLPO](assets/flumen.png)

# POLPO-Tempo Finance Nano

**Flumen Research**  ·  Research Preview  ·  Matteo Trapasso  ·  v0.1.0

[POLPO-Gen](https://github.com/flumen-research/polpo-gen) · [POLPO-Tempo](https://github.com/flumen-research/polpo-tempo) · [Finance Nano](https://huggingface.co/flumen-research/POLPO-Tempo-Finance-Nano)

**POLPO — Probabilistic Operator Learning for Predictive Optimization**

Generate joint financial scenarios from synchronous histories with **13,964 learned parameters**. Coupling-37 forecasts all assets together, keeping each draw aligned across time. Use it to study uncertainty, portfolio losses and dependence with frozen zero-shot inference.



## Start on CPU

Clone `git clone --branch v0.1.0 https://github.com/flumen-research/polpo-tempo.git` and enter `polpo-tempo`, or download the complete repository including both safetensors files. From its root on Linux with Python 3.12, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install .
sha256sum -c CHECKPOINTS.sha256
python example.py
python examples/minimal.py
python verify.py
```

The local loader uses PyTorch, NumPy and safetensors. It runs offline after installation. Keep the model directory available separately from the installed Python module. No Gen checkout, account, remote code execution or Transformers integration is required.

```python
import numpy as np
from polpo_finance import FinanceNano

model = FinanceNano("base", "Coupling-37.safetensors")
prices = np.loadtxt("history.csv", delimiter=",").T
paths = model.sample(prices, mode="price", horizon=21, num_samples=2048, seed=37)
print(paths.shape)  # torch.Size([1, 2048, 3, 21])
```

Provide finite levels shaped `[asset, time]` or `[batch, asset, time]`, oldest first. Use 2–100 assets, at least 32 observations and 1–260 future steps. Use strictly positive prices for `price` and additive levels for `signed`. Output axes are batch, draw, asset, lead. The first lead follows the final observation. Preserve draw identity when computing portfolio statistics.

The 260 rows in history.csv are an example, with no fixed maximum history length in FinanceNano. The standalone Hybrid loader requires 49 observations. FinanceNano accepts 32. Single series and missing observations are unsupported. Supply synchronized levels at regular intervals. Sampling uses float32, defaults to signed levels, 1,000 draws, horizon 21 and seed 42. Repeat a call with the same seed, shapes and software for the same draws. Advanced callers may pass `noise=(normals, uniforms)` with output-shaped standard normals and independent [batch, draw] uniforms in [0,1).

## A buy-and-hold experiment

Allocate 100,000 equally across three synthetic assets without fees or rebalancing. Count paths crossing below 95,000 on any sampled date.

```python
wealth = 100_000 * (paths[0].numpy() / prices[:, -1:]).mean(axis=1)
print(np.quantile(wealth[:, -1], [.05, .5, .95]).round(2))
print((wealth.min(axis=1) < 95_000).mean())
```

Reference CPU output gives terminal wealth **94,142.80 / 100,071.43 / 105,921.36** and a crossing frequency of **277/2,048** (13.53%). The mini-PC returned 105,921.35 for the upper quantile. Changing hardware or versions may change seeded draws. For optional CUDA execution (untested on this CPU host), install a CUDA-enabled PyTorch build, pass `device="cuda"` to the constructor and move paths to CPU before NumPy conversion. Memory grows with draws × assets × steps. Use smaller batches and distinct seeds when needed.

![Synthetic history, coherent paths, uncertainty, dependence and loss estimates](assets/scenarios.png)

Run [the notebook](scenarios.ipynb) from this directory in the installed environment. To regenerate the plots install Matplotlib and run `python illustrations.py`.

![Forecasts for three synthetic prices and buy-and-hold wealth](assets/fans.png)

### Try another history

```bash
python -m pip install '.[hub,plots]'
python examples/forecast_csv.py --input examples/example.csv --horizon 21 --samples 2048 --output results
python examples/fans.py
python -m unittest discover -s tests -v
```

The shaded bands cover the central 50%, 80% and 95% at each step, without simultaneous path guarantees. In the synthetic example, breaking dependence by shuffling complete paths independently across assets reduced the observed crossing fraction from 13.53% to 2.64% in one shuffle. The individual asset paths stayed unchanged. See [CSV format, dependence control and Sterling procedure](examples/README.md).

### Use the versioned Hub weights

With the hub extra installed, `from polpo_finance import from_hub` and `model = from_hub()` download the two tensor files and base config at v0.1.0. The loader checks both weight digests and fails if they are unavailable or incorrect. No random model is substituted.

## Training and architecture

![From observed levels to joint scenarios](assets/architecture.png)

Can training on simulated systems teach a model to forecast unfamiliar time series? Gen holds the hidden simulator state fixed at a forecast origin and draws new disturbances for each future. More branches reveal variation at that state. An observer sees only measurements. Several hidden states may fit those measurements, so learning a conditional distribution from history also requires accounting for that ambiguity.

Tempo learns from histories and their joint futures. Marginals describe one variable at one date. Temporal dependence links dates and cross-variable dependence links assets. With identical individual loss probabilities, two assets that fall together can breach a portfolio limit more often than two that offset each other. Keep the same draw index to estimate joint events. Finance is the first specialist application. A general-purpose foundation model remains a research goal.

Founding manuscript in preparation by Matteo Trapasso, *POLPO: Probabilistic Operator Learning for Predictive Optimization* — *Learning Joint Time-Series Forecasts from Synthetic Dynamical Systems*.

Hybrid estimates the predictable movement and how shocks persist. Coupling changes how strongly assets move together and how uncertainty grows. The same scenario shares a tail multiplier over assets and dates.

Gen R03 supplies the synthetic law for the original E37 component (32,768 systems). Subsequent synthetic training produced Hybrid-37 (12,686 parameters). The final correction trained on 31,488 synthetic systems for 1,600 updates with Hybrid frozen. The release contains inference and weights. R03 alone cannot reproduce all training stages.

A shared 46 → 24 → 6 network adjusts innovation correlation, horizon scales and a common tail mixture using observed history. Conditional Gaussian shocks pass through a Cholesky factor and temporal filters. Price displacements use a bounded log transform. See [equations and objective](ARCHITECTURE.md) and [configuration](config.json). The base directory preserves its own historical format and standalone context metadata.

## Evidence and limits

| Study | Coupling-37 result | Interpretation |
|---|---|---|
| Internal synthetic qualification | 77 mandatory and 19 additional checks passed, 504 permutation checks | Frozen criteria within this research programme |
| Synthetic confirmation | 10,816 new systems, 52 laws, 128 reference and 256 forecast paths per history | Related simulator, same research team |
| M6 retrospective | RPS 0.155936 vs Hybrid 0.155781 and historical winner 0.156445 | Inserting Coupling alone would place first among 164. No official entry. |
| Local FinStressTS | Normalized aggregate CRPS 0.811201, 8th of 27 | Adapted one-step evaluation, 30 panels of 50 series, 100 draws, mixed fitted and zero-shot methods. Bootstrap, PathFM and five others scored better. |
| Historical portfolios | Average basket rank 4.2/13 vs Hybrid 3.4/13 | Eleven statistical controls and two POLPO models. Original comparison. |

In a separate modern M6 field, native paths ranked 4/13. Nine deciles coupled by an imposed historical Gaussian copula ranked 1/23. These answer different questions. The 95% paired monthly bootstrap interval for native RPS minus the historical winner spans −0.001920 to +0.000927 across just 12 periods. One 25-observation M6 history required a research driver outside this loader's supported range.

The original 13-method historical study includes 696 rolling origins on 682 dates through 2024. The five baskets overlap. Mean portfolio CRPS uses wealth relative to starting wealth. Lower is better. The primary lead is 21 sessions or one monthly observation for metals.

| Basket | CRPS | Above lowest CRPS | Marginal 90% coverage |
|---|---:|---:|---:|
| FX | .005982 | 0.54% | 87.6% |
| Equity | .020945 | 1.52% | 93.5% |
| Energy proxy | .018750 | 1.73% | 90.5% |
| GBP portfolio | .017867 | 0.05% | 90.0% |
| Precious metals | .029556 | 1.57% | 78.4% |

Only differences against deterministic persistence survived 5% Holm correction over 60 paired comparisons. Market diversity is limited, with prior retrospective development exposure. Precious metals show substantial undercoverage. Rare shocks can fall outside every simulated path. Tail probabilities are sensitive to the shared mixture, finite path count and price transform. There is no demonstrated trading profitability. Use for research, outside production trading or investment advice.

## Extended historical comparison

The completed development replay added five statistical controls and PathFM to the original field. At the same primary leads, Coupling-37 ranked as follows by portfolio CRPS. A smaller rank is better.

| Basket | Native joint rank | Lowest CRPS method |
|---|---:|---|
| Energy | 5/19 | Filtered block resampling |
| Equity | 6/19 | Filtered block resampling |
| FX | 8/19 | DCC-t |
| GBP | 2/18 | Hybrid |
| Metals | 12/18 | EWMA |

Only the native comparisons against flat persistence survived 5% Holm correction. PathFM produced extreme draws on energy and equity under this adapter. It had numerical failures on GBP and metals and completed 53 of 54 retrospective event windows. Missing scores were left out. DeepAR and TiRex were unscored.

A separate seven-model comparison used nine marginal deciles and imposed the same historical Gaussian copula at each lead. It included Chronos-2, Chronos-2 Synthetic, TimesFM, ci-proto, EXAONE Finance and the two POLPO models. This measures reconstructed endpoint risk. It cannot establish native path quality, temporal dependence or tail performance beyond the reported deciles. The rolling origins overlap and pretraining overlap for external models is unknown. The results do not establish general superiority.

Across the five primary comparisons with filtered historical simulation, every paired 99% interval included zero. The seven-model reconstructed ranks for energy, equity, FX, sterling and metals respectively were 6, 3, 2, 3 and 4. These use a common copula and a different comparator set.

### Calibration and transfer

![Synthetic interval coverage](assets/coverage.png)

Rebuild this summary with `python examples/coverage.py` after installing the plots extra.

On separate synthetic draws at lead 260, Coupling recorded marginal CRPS 10.34024, portfolio CRPS 4.17523, energy 35.60837, variogram 3.64167 and spatial error 1.47112 (3.63% below Hybrid's 1.52653). Coverage was 78.25% and 91.76% for nominal 80% and 95% intervals. Fourteen of 52 families missed 80% by more than five percentage points. The signed forecast center cannot sustain oscillations. Retrospectively selected shock cases showed substantial underestimation. Internal checks confer no certification.

On FEV-Bench a research adapter completed 100/100 tasks (235,039 forecasts). Against Seasonal Naive, scaled quantile loss skill was +8.80% with 72 wins, and mean absolute scaled error skill was −8.94%. Default SQL placement was 48/52. The adapter padded short histories, handled missing and constant data, split large panels and extended recurrences to singleton series and horizons through 288. These scores measure marginal and point forecasts outside the native API.

## CPU performance

AMD Ryzen 5 7640HS, Ubuntu x86-64, Python 3.12.3, PyTorch 2.7.1+cpu, NumPy 2.5.5, safetensors 0.8.0. One PyTorch thread, one panel of three synthetic prices with 260 observations, seed 37. Entries are median / p95 milliseconds per sample call over 20 repetitions after two warm-ups per cell. The process reached 605.5 MiB peak RSS over the sweep. Loading took 2.05 ms and the first 2,048 × 21 run including imports and loading took 1.56 s from script start. These timings depend on the host.

| Steps | 128 draws | 512 | 2,048 | 10,000 |
|---:|---:|---:|---:|---:|
| 1 | 3.84 / 4.29 | 3.85 / 4.01 | 4.06 / 4.17 | 4.80 / 5.00 |
| 5 | 3.84 / 4.12 | 4.14 / 4.25 | 5.05 / 5.22 | 12.20 / 12.45 |
| 21 | 3.98 / 4.01 | 4.62 / 4.81 | 9.87 / 13.14 | 38.07 / 40.48 |
| 63 | 4.28 / 4.50 | 5.98 / 6.36 | 19.95 / 20.61 | 103.40 / 110.36 |
| 126 | 4.91 / 5.15 | 7.79 / 8.30 | 35.74 / 36.31 | 209.93 / 214.56 |
| 260 | 5.92 / 6.44 | 11.77 / 12.12 | 80.60 / 81.42 | 487.89 / 498.47 |

## Reuse

[Apache-2.0](LICENSE) covers the code and weights. Cite Matteo Trapasso, *POLPO-Tempo Finance Nano*, v0.1.0, with the checkpoint digest in [CHECKPOINTS.sha256](CHECKPOINTS.sha256). See [CITATION.cff](CITATION.cff). Independent calibration studies remain open.

## Google Colab

[Colab setup](colab.ipynb) uses a downloaded standalone repository ZIP and a fresh runtime. Hosted execution remains untested.
