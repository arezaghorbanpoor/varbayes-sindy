# Experiments

The research references credit the methods and the published benchmark setups used below. [References](references.md)

Run these commands from the repository root after installing the package. New result files go in `results/runs/` in the commands below. The release results remain at the paths cited in the verification report. JSON records include derivative order, smoothing, seeds, and the scoring and forecast horizons where applicable. [Verification](verification.md)

## Matched comparisons

```sh
python -m sindy_vi.benchmarks.benchmark --system lv --steps 2000 --seeds 11 22 33
python -m sindy_vi.benchmarks.benchmark --system lorenz --collapsed-vi --seeds 11 22 33
python -m sindy_vi.benchmarks.lorenz_vi_mcmc_benchmark --case clean --seed 987 --clean-vi-steps 2000 --output-dir results/runs/floor1
python -m sindy_vi.benchmarks.lorenz_vi_mcmc_benchmark --case clean --seed 987 --clean-vi-steps 2000 --floor-multiplier 10 --output-dir results/runs/floor10
python -m sindy_vi.benchmarks.lorenz_vi_mcmc_benchmark --case both --seed 11 --inference-seed 101 --window 11 --output-dir results/runs/lorenz-noisy
```

The matched Lorenz runner gives standard VI, collapsed VI, marginal Hamiltonian Monte Carlo (HMC), and sequentially thresholded least squares (STLSQ) the same regression data. Array hashes identify the inputs. The two VI fits use the same prior hyperparameters, particle count, learning rate, and decay. Standard VI can record intermediate checkpoints. The runner scores all four methods on the same held-out initial condition and reports interval-width ratios and median differences for active and inactive terms. Assess the HMC reference from its four chains using rank-normalized split R-hat, effective sample sizes, and large energy errors.

Forecast subsets retain complete joint coefficient draws. A failed path contributes through its last returned output time. Its failure record brackets the loss of the path between grid times where available. Bands at each time condition on draws reaching that time. Use `--rollout-draws` in the matched runner or `--diagnostic-draws` in an example to repeat the calculation at increasing sample sizes. Headless forecast summaries also include pointwise quantiles, surviving counts and sensitivity to nested draw subsets. Failure frequencies from small subsets have substantial sampling error. AutoDelta produces point estimates and has no reported uncertainty intervals.

## Priors, guides and model selection

```sh
python -m sindy_vi.benchmarks.sweep --system DDo --families Horseshoe --guides custom --windows 0 7 11 21 --noise .01 .02 .05
```

The sweep passes optimizer options to the shared runner. Each comparison specifies the support cutoff, prior and guide settings, particle count, learning-rate decay, draw count, and preprocessing window. LV uses a fixed floor of .005. The other examples compute the floor as 0.0001 times the RMS training rate. Each run records the numeric floor and optimizer settings.

For a separate discovery problem, `sindy_vi.numerics.select_effect_threshold` selects a cutoff on a validation trajectory using term RMS contributions in declared target units. It returns a physical coefficient array and mask. Reserve a third trajectory for evaluation. The six synthetic examples keep their original physical cutoffs for comparability.

## Posterior calibration and observed trajectories

```sh
python -m sindy_vi.benchmarks.calibration --mode sbc --data-seeds 11 22 33 44 --steps 500 --draws 250 --output results/runs/sbc.json
python -m sindy_vi.benchmarks.calibration --mode regression --design correlated --inference-seeds 101 202 --output results/runs/fixed.json
python -m sindy_vi.benchmarks.calibration --mode trajectory --methods raw smoothed weak --initial-seeds 91 92 --data-seeds 11 22 33 --inference-seeds 101 202 --output results/runs/trajectory.json
python -m sindy_vi.benchmarks.calibration --mode trajectory --design missing --dt .025 --samples 601 --units 10 --output results/runs/missing.json
```

Simulation-based calibration (SBC) draws coefficients, residual SD, and observations from the same Student-t regression model used for fitting. It records the rank of each simulated parameter among its posterior draws. Fixed-truth regression assesses repeated-data interval coverage. The LV trajectory study uses three training initial conditions per initial-condition seed and an untouched test orbit. Change `--dt` and `--samples` together to keep the time span fixed. The missing-term condition removes the true interaction from the feature library. The correlated trajectory condition appends a linear combination of two existing columns, creating exact collinearity. Assessment includes held-out derivative RMSE and coverage of the retained physical coefficients. Optimizer replications on identical data are averaged within dataset before averaging coverage across datasets.

The weak form integrates library columns against a compact polynomial test function and transfers the time derivative to that function. Windows have disjoint interiors. Pass a known window residual covariance to `weak_regression` for Cholesky whitening. The default uses area-normalized windows with no covariance whitening. Nonlinear feature errors can depend on the coefficients and are still present in this model.

## Numerical cost and identifiability

```sh
python -m sindy_vi.benchmarks.scaling --n 100 400 --p 2 4 --k 1 2 --conditions 1 5 --output results/runs/scaling.json
python -m sindy_vi.benchmarks.scaling --n 8 --p 64 --k 2 --conditions 1 100 --output results/runs/wide.json
```

Tall designs use an independent importance-sampling reference. Each backend warms up, then fits increasing step budgets at the same precision. Reported success requires all tested marginal quantiles to lie within the specified fraction of the reference width. The runner records failures of the reference and unmet tolerances. Wide designs compare the production singular-vector conditional with an independent observation-space Woodbury solve at fixed scales. Variance and mean discrepancies accompany the timings.

Collapsed VI uses a thin SVD of the prior-scaled projected design. This preserves the variance of unidentified directions without forming a coefficient precision normal matrix. Standard VI can use a QR projection and the orthogonal residual contribution. `projected_likelihood=False` enables a direct row-wise evaluation. The custom symmetric guides use their fitted coefficient location for the mean. Sampling still supplies intervals and trajectories.

## Physical checks

| System | Held-out diagnostics |
|---|---|
| Lotka–Volterra | Positivity and maximum drift of the first integral |
| Duffing | Energy balance along the reference orbit and at three test amplitudes |
| Pendulum | Restoring-acceleration error at five angles |
| Van der Pol | Peak times, period, amplitude and return time after perturbing a point on the reference cycle |
| FitzHugh–Nagumo | Spike timing, interval between peaks and slow-equation residual on the reference nullcline |
| Lorenz | Short-horizon error, lobe occupancy, state moments and vector-field symmetry |

The Duffing parameters and pendulum setup use published benchmarks. [DSINDy Duffing parameters](https://arxiv.org/html/2211.05918#S5) · [SINDy-SA pendulum experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC9424817/#Sec8)

Finite-window state moments describe the evaluated orbit. Increase the observation horizon and use independent initial conditions before drawing attractor-level conclusions.

## Cylinder-wake POD interface

```sh
python -m sindy_vi.examples.cylinder_wake wake_modes.npz --steps 2000 --draws 1000
```

Supply a NumPy archive with these keys.

| Key | Shape or type | Meaning |
|---|---|---|
| `time` | `(samples,)` | Common increasing sample times in stated units |
| `train` | `(training_runs, samples, 2)` | Paired POD coefficients from transients and saturated oscillations |
| `heldout` | `(test_runs, samples, 2)` | Independent trajectories from other starting amplitudes |
| `coordinates` | Unicode scalar | Two mode identities, common basis, mean subtraction, amplitude normalization and time units |
| `provenance` | Unicode scalar | Data producer, experimental or simulation conditions and source |

The interface assumes an oscillatory mode pair with a common amplitude normalization and a centered equilibrium. It fits the rotationally equivariant cubic normal form with four coefficients. Each posterior draw yields a growth rate, and draws admitting a cycle yield its saturation amplitude, frequency and radial stability exponent. The result reports the fraction of all draws with a stable cycle. The amplitude, frequency in cycles per time unit, and radial exponent intervals condition on cycle existence. Held-out scores compare the fitted mean trajectory with the reference, using the final quarter of the samples for amplitude and frequency. The supplied automated check uses analytic Stuart–Landau transients. A real wake study requires independently collected or simulated POD time series.
