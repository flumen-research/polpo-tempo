# Reading a joint forecast

Run from the repository root with the installed package. The three columns A, B and C are the first, second and third artificial asset prices in history.csv, with headers added. No real tickers, currencies or calendar are implied. Each row is one synchronized observation, earliest first.

    python examples/forecast_csv.py --input examples/example.csv --horizon 21 --samples 2048 --output results

Use a new output directory. Supply 2–100 unique headers and at least 32 rows of positive finite prices. Remove date and identifier columns after aligning closes. The tool assumes regular spacing and cannot detect unsorted dates. It requires two or more draws for correlations. Start small because memory scales with draws × assets × horizon. The default seed is 37. The output forecast.npz contains paths [1,draw,asset,lead], assets, pointwise quantiles [7,asset,lead] at 2.5/10/25/50/75/90/97.5%, and two wealth arrays [draw,lead]. Load with NumPy using allow_pickle=False.

The joint portfolio buys equal initial amounts and holds fixed units. The control independently permutes whole draws per asset once, preserving each asset's empirical path distribution while breaking alignment across assets. Terminal Pearson correlations describe linear co-movement. Lower co-movement can reduce the spread of a diversified basket. Compare terminal standard deviation, simultaneous terminal declines and the frequency of any sampled close below 95,000. Maximum drawdown measures the largest percentage fall from a running peak including the initial 100,000. The fixed threshold has a different reference. A single permutation has sampling noise. Finite scenario frequencies can change with the seed and are conditional on the fitted model.

## Sterling with your own authorized data

Align daily closes of the S&P, NASDAQ Composite, Russell and XOM series on common dates. Check index variants, adjustments and fixing times against your source. Divide USD prices by same-date USD per GBP. Supply the four resulting GBP columns in that order and label them SP,NASDAQ,Russell,XOM. Exclude all observations after your forecast origin.

    python examples/forecast_csv.py --input sterling.csv --sterling --horizon 21 --output gbp

Initial exposures are £35,000, £25,000, £10,000 and £10,000 plus £20,000 idle cash, with no fees or rebalancing. For rolling evaluation, repeat with a separate prefix and output directory per origin. Compare mean predicted crossing frequency to the fraction of windows where the realized fixed-unit portfolio ever closed strictly below £95,000 over the next 21 sessions. A recovery still counts. Historical development results averaged 10.29% predicted by Coupling and 6/76 (7.89%) observed. Neither is a single forecast. This procedure illustrates the calculation. It does not include historical inputs, exact vintages or a replication of that study.
