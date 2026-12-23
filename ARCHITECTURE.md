# Coupling-37 · a frozen joint scenario forecaster

The application consumes synchronous finite levels shaped [batch, asset, time]. Use signed levels or a panel of positive prices. The price transform is log(100 x / first price). The forecast maps log displacements p back to last price times exp(4 tanh(p/4)). This finite tail cap changes moments in price space. Signed displacements are added to the last level. The output [batch, draw, asset, lead] preserves the scenario index across assets and time. Never sort paths independently by date to reconstruct a scenario.

Hybrid-37 supplies 12,686 fixed parameters. A shared 46 → 24 → 6 perceptron with SiLU adds 1,278 including biases and the unused sixth output. The deployed design slices the first 46 features. Later experimental columns have no role. These summarize multiscale return amplitudes, autocorrelation, lagged cross-sectional evidence, sign and volatility statistics. The same weights act on each asset. The model uses no instrument ID, calendar, process label or announcement input.

## Conditional law

Let C be the base innovation correlation. Write z for the raw final layer and p,q,r,u for its first four tanh outputs. The correlation used in the Cholesky draw is

    w = 0.32 sigmoid(3 mean_assets(z_5) − 1.5)
    C* = (1 − w) C + w I.

Convex shrinkage retains unit diagonal and positive definiteness of a positive definite input. It does not determine terminal correlation after temporal filtering. The Cholesky factor depends on ordering. The permutation test rotates Gaussian inputs to couple draws. Reusing an unrotated noise tensor after swapping assets need not reproduce the same path.

Let L be 0.2 times the asset lag evidence plus 0.8 times its panel maximum, multiplied by (1 − 0.65 S). S clips four times the magnitude of the panel mean first autocorrelation to [0,1]. P clips five times the panel average of half the lag-2 and lag-5 excess over the corresponding powers of lag-1. The signed-coordinate log scale at lead h is

    a_h = .145 (1 − exp(−(h−1)/24)) L sigmoid(2.2p)
          + (.155 P q + .012 S r) (1 − exp(−(h−1)/110)).

The tail multiplier T* clips T + .27 mean_assets(u) to [1.001,2.7]. A common uniform selects radius T* with probability .1 and sqrt((1−.1 T*²)/.9) otherwise. Its second moment is one. Given the same uniform and the base path generated with C*, center at the base conditional mean, multiply by exp(a_h) and the new-to-old radius ratio, then restore the mean. This is a path-level mixture. It neither predicts event arrivals nor provides independently adjustable tails for each asset.

## Estimation

The Coupling correction alone trained on 31,488 synthetic systems. Leads were 1, 5, 21, 63, 130 and 260. The frozen covariance response yields analytic marginal scales. The objective combines a weighted two-radius Gaussian CRPS in normalized displacement space with absolute log-scale error (.016), squared log adjustment (.13), a symmetric interval penalty (.009), squared tail movement (.0007) and a log-one-plus relative Frobenius discrepancy (.059) between C* and terminal branch correlation. The interval surrogate uses 1.28155 standard deviations and absolute residuals. Its coefficient does not turn the mixture into a Gaussian. Targets are clipped at 100 normalized units. The composite is a regularized surrogate with no general strict-propriety guarantee. The spatial term compares an innovation matrix with a terminal target and is a proxy. No covariance target or reference branch is needed at inference.

The portfolio and coverage diagnostics do not certify continuous-time barrier probabilities, execution or future performance. In particular the learned scale can still respond incorrectly to a change in observation count.

## Following one scenario through the code

In [statistics.py](src/polpo_tempo/statistics.py), subtract the final working level and divide by the sample standard deviation of changes (floor 1e−6). [model.py](src/polpo_tempo/model.py) embeds 30 features per asset through 40 and 32 units. Concatenating each embedding with the panel mean gives 64 features. A 48-unit layer reads out eight values. [core.py](src/polpo_tempo/core.py) combines these with historical descriptors in Hybrid. The predictable displacement comes from drift and a filtered state. The stochastic component adds correlated innovations that persist through time.

For batch B, draw count N, assets A and horizon H, multiply independent normal arrays [B,N,A,H] by the lower Cholesky factor [B,1,A,A]. In core.path, for a single asset and path, write F(k,x) for the recurrence yₜ = k yₜ₋₁ + xₜ starting at zero. With the law08 coefficients, correlated draws z and one shared radius R, compute

    m₁ = z₁
    mₜ = (zₜ + b zₜ₋₁) / sqrt(1 + b²)    for t > 1
    v = m + slow F(d,m)
    s = F(a, drift + amplitude × R × v)
    displacementₜ = sd × (sₜ + gain × (sₜ − sₜ₋₁))

Here a is a recurrence coefficient, distinct from the log adjustment above. [residual.py](src/polpo_finance/residual.py) supplies blend before sampling and apply after it. The predictable signed center cannot sustain repeated oscillations even when individual stochastic paths turn many times. [FinanceNano](src/polpo_finance/__init__.py) restores units and checks finiteness.
