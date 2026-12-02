# Release verification

Tests ran on Windows with Python 3.11.18, PySINDy 2.0.0, Pyro 1.9.1, CPU PyTorch 2.15.0, NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.7.2.

| Check | Result |
|---|---|
| Unit suite | 34 tests passed with zero skips. The suite includes the independent dense Gaussian marginal and numerical gradients for all three collapsible priors. |
| Optimizer doctest | Passed. |
| Conditional stability | Compared both means and the variances of the sum and contrast for duplicate and nearly duplicate columns at four residual SDs, down to 1e-9. |
| Initialization and scaling | Verified physical automatic-guide locations before the first update, QR on and off, cloned initial guesses, cold starts without least squares, and noninteger constants. |
| Public workflows | All six synthetic examples ran under both VI backends at a two-step smoke budget. The three LV benchmark cases ran through their CLI. All LV notebook code cells ran in order with the configured 2,000-step fit and the 100-draw rollout. |
| Forecast failures | A finite-time blow-up test retained the early part of the path and reported the last successful and first missing output times. |
| Package | Built and installed a 1.0.0 wheel locally, then invoked the installed Lorenz CLI from outside the checkout. |
| Wake POD interface | Fitted known Stuart–Landau transients and completed the held-out forecast using the same NPZ entry point as external POD data. This is a synthetic interface test. |

## Matched Lorenz controls

The clean training set has 601 time samples, ten polynomial features, and three equations. Both VI fits used 2,000 steps. HMC used four chains with 650 warmup and 1,000 retained iterations per chain. The two runs use the same inputs and vary the floor on the derivative residual SD. The table gives central 95% interval widths for the coefficient of `x0` in the first Lorenz equation. Its true value is −10.

| Residual SD floor | Standard VI width | Collapsed VI width | HMC width |
|---:|---:|---:|---:|
| 0.00657551 | 0.059406 | 0.0019621 | 0.00056964 |
| 0.0657551 | 0.061157 | 0.015242 | 0.0054224 |

For this coefficient, a tenfold increase in the floor widened the HMC interval by about 9.5 times. The clean controls reported zero large energy errors. Maximum split R-hat over coefficients and the residual SD was below 1.002 for both runs. The JSON includes diagnostics over all latent scales, as well as point estimates, forecast failures and STLSQ scores. [Base floor](../results/lorenz/window-0_clean_seed-987.json) · [Tenfold floor](../results/lorenz_floor_x10/window-0_clean_seed-987.json)

## Noisy Lorenz comparison

With state noise SD 0.05, an 11-sample smoothing window, data seed 11 and VI seed 101, the thresholded physical coefficient errors were 3.815% for standard VI, 0.483% for collapsed VI, 0.297% for refined HMC and 0.581% for STLSQ. The initial four-chain pass had one large energy error. The longer pass used 900 warmup and 2,100 retained draws per chain, had zero large energy errors and a maximum R-hat of 1.003 across the complete parameter set. These values describe one paired dataset. [Noisy comparison, both HMC passes and forecast quantiles](../results/lorenz_noisy/window-11_both_seed-11.json)

## Numerical checks and calibration workflow

- The wide-design check used eight rows, 64 features, and two equations. At design condition numbers of 1 and 100, the largest discrepancies from the independent observation-space calculation were below 2e-13 for the conditional mean and 4e-14 for the marginal variance. [Wide-design comparison](../results/scaling/wide.json)
- Short runs exercised the timing, AutoDelta sweep, and headless trajectory-diagnostic entry points. Timing values depend on the machine and its load.
- The calibration runner emits posterior ranks and interval inclusion statistics. The experiment guide describes how to repeat those checks across simulated datasets. Wider calibration studies and validation on measured or CFD wake data remain open. [Calibration commands](experiments.md#posterior-calibration-and-observed-trajectories)
