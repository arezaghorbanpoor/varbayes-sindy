# VarBayes-Sindy

[![Zenodo DOI 10.5281/zenodo.24748233](https://zenodo.org/badge/DOI/10.5281/zenodo.24748233.svg)](https://doi.org/10.5281/zenodo.24748233)

Standard and collapsed variational inference for sparse ODE discovery with PySINDy. Given time-series data and a library of candidate terms, the package estimates a joint posterior over the coefficients of an ordinary differential equation (ODE). It provides sparse point estimates for inspecting the discovered equations and joint coefficient draws for propagating uncertainty into trajectories.

- **Two inference backends.** Standard variational inference (VI) fits an approximate posterior in Pyro. Collapsed VI integrates out the coefficient block while fitting the scale posterior, then samples coefficients from their conditional Gaussian distribution.
- **Six runnable examples.** Fit known dynamical systems and evaluate the learned equations on held-out trajectories. Start with the [Lotka–Volterra notebook](notebooks/LV_example.ipynb) for a worked example.
- **Matched Lorenz benchmarks.** Compare both VI backends with marginal Hamiltonian Monte Carlo (HMC) and sequentially thresholded least squares (STLSQ) on the same regression data. The clean runs include a residual-floor sensitivity check. [Verification report](docs/verification.md)

## Quick start

Use Python 3.11 to reproduce the tested environment. From a clone or source download, install the package and run a short, headless Lotka–Volterra example:

```sh
python -m pip install -e .
python -m varbayes_sindy.examples.ex_LV --collapsed-vi --guide student-t --noise 0 --smoothing-window 0 --exact-derivatives --steps 10 --no-show-posterior-trajectories --show-diagnostics
```

The command prints the thresholded equations and a diagnostics report. The 10-step budget checks that the workflow runs. Omit `--steps 10` to use the default 2,000 steps. The example supplies exact rates from the clean simulator so you can inspect inference without differentiation error.

For the notebook, install the optional dependencies in the same environment and launch JupyterLab:

```sh
python -m pip install -e ".[notebook]"
python -m jupyterlab notebooks/LV_example.ipynb
```

For an IDE run, open the repository root, select the project interpreter, and run [`run_lv.py`](run_lv.py). It uses a different configuration to illustrate measurement noise and smoothing. The measurement noise SD is 0.10, the smoothing window is 11 samples, and the fit uses collapsed VI with the horseshoe prior.

## Examples and defaults

Run `python -m varbayes_sindy.examples.ex_Lorenz --help` for shared options. Run `python -m varbayes_sindy.benchmarks.sweep --defaults` to regenerate the command-line defaults table. The score endpoint is the end of the held-out evaluation grid. The plot endpoint is the end of the posterior forecast.

| Example | Steps | State noise SD | Smoothing window | CLI prior | Score end | Plot end |
|---|---:|---:|---:|---|---:|---:|
| Lotka–Volterra (`ex_LV`) | 2000 | 0.05 | 11 | Horseshoe | 30 | 45 |
| Lorenz (`ex_Lorenz`) | 5000 | 0 | 0 | Horseshoe | 5 | 10 |
| Van der Pol (`ex_VDPo`) | 3000 | 0.02 | 0 | Horseshoe | 20 | 40 |
| Duffing (`ex_DDo`) | 5000 | 0 | 0 | Student-t | 10 | 10 |
| Damped nonlinear pendulum (`ex_DNP`) | 5000 | 0.05 | 0 | Student-t | 30 | 30 |
| FitzHugh–Nagumo (`ex_FN`) | 5000 | 0.01 | 0 | Student-t | 120 | 120 |

The examples use standard VI by default. The Lotka–Volterra CLI pairs a horseshoe prior with its custom guide. The Python `ex_LV.run()` defaults instead to `guide="auto"`, which pairs a Student-t prior with a multivariate normal guide. With collapsed VI, `--guide` selects the prior. The supported collapsed families are horseshoe, Student-t, and Laplace. Use `--data-seed` and `--inference-seed` to control data and optimizer randomness independently.

## Python interface

```python
from varbayes_sindy.examples.ex_Lorenz import run

model, report, t, observed, heldout = run(
    collapsed_vi=True, data_seed=11, inference_seed=101,
    show_diagnostics=True, show_posterior_trajectories=False, diagnostic_draws=32,
)
draws = model.optimizer.sample_posterior(200, random_state=17)
```

Import `VarBayesSindy` from `varbayes_sindy` to use it as a PySINDy optimizer or fit a feature matrix directly with `VarBayesSindy(...).fit(theta, derivatives)`. The design matrix has one column per candidate term and the target array has one column per state equation. The optimizer exposes the unthresholded mean (`posterior_mean_coef_`), the thresholded mean (`sparse_coef_`), the optional least-squares refit (`debiased_coef_`), and the joint coefficient draws in physical units (`beta_samples`).

## Methods and related work

The model uses the SINDy candidate library and a Gaussian likelihood for state derivatives conditional on the supplied feature matrix. In standard VI, a guide approximates the joint posterior of the coefficients and scales. In collapsed VI, the coefficients are integrated out analytically for each set of scales. A prior-scaled singular value decomposition evaluates the marginal likelihood and helps preserve uncertainty along poorly identified directions. Joint draws are recovered from the conditional Gaussian. [Implementation guide](docs/data_flow.md#estimatorpy)

| Related work | What VarBayes-Sindy shares and what it studies |
|---|---|
| **SINDy and PySINDy** | The original SINDy method identifies a sparse subset of a candidate function library. VarBayes-Sindy uses that library formulation and PySINDy's optimizer interface, feature libraries, differentiation, and STLSQ baseline. It adds an approximate coefficient posterior alongside the sparse equations. |
| **PySINDy `SBR`** | The upstream optimizer runs NumPyro's No-U-Turn Sampler with a regularized horseshoe prior in a derivative regression. This project adapts the horseshoe sampler, adds standard and collapsed VI backends, and compares them with a separate matched marginal HMC implementation. |
| **UQ-SINDy** | Hirsh et al. study parameter and model uncertainty using sparsifying priors and MCMC with a likelihood on observed trajectories. Here the fit conditions on a feature matrix and derivative targets. ODE integration is used afterward to assess held-out trajectories and propagate coefficient uncertainty. |
| **VENI, VINDy, VICI** | Conti et al. also use variational inference to learn sparse dynamical equations. Their broader framework can learn reduced coordinates and dynamical equations together, and VINDy can run with supplied coordinates. This project takes the state coordinates and library as given and examines coefficient marginalization under a matched derivative likelihood. |
| **Weak SINDy and VI-SINDy** | These methods use weak or variational integral formulations for system identification. The calibration runner includes a weak-form preprocessing option. The two VI backends refer to variational inference over regression parameters. |

The benchmark compares inference methods under one regression setup. The reported Lorenz errors and interval widths describe the archived data, priors, and settings. Use repeated-data calibration to assess coverage across systems. Measurement noise can affect both the feature matrix and the estimated derivatives. Forecast bands from the example therefore represent coefficient uncertainty conditional on the fitted model and the held-out initial state. For exact rates, use a positive `sigma_floor` in derivative units and check sensitivity to it. [Research references](docs/references.md) · [Experiment guide](docs/experiments.md) · [Verification report](docs/verification.md)

The default likelihood has a common derivative residual standard deviation. Positive `residual_scales` specify fixed relative multipliers for each equation. The effective equation scales are available as `equation_sigma_samples_`. Forecast integration can add state observation noise through `observation_sigma` in `integrate_coefficient_draws()`.

## Repository guide

| Location | Contents |
|---|---|
| [Package](varbayes_sindy/) | Optimizer, priors, guides, regression preprocessing, and trajectory diagnostics |
| [Examples](varbayes_sindy/examples/) | Six synthetic ODEs and their shared setup |
| [Benchmarks](varbayes_sindy/benchmarks/) | Paired comparisons, prior and guide sweeps, calibration, and numerical scaling |
| [Documentation](docs/) | Experiment commands, data flow, related work, and release verification |
| [Reference outputs](results/) | Archived Lorenz comparisons and the wide-design numerical check |
| [Tests](tests/) | Optimizer, numerical regression, and command-line checks |

Run the tests with `python -m unittest discover -s tests -v` and the estimator doctest with `python -m doctest varbayes_sindy/estimator.py`.

## Citation

> Ghorbanpoor, A. (2026). *VarBayes-Sindy* (version 1.0.0). Zenodo. [10.5281/zenodo.24748233](https://doi.org/10.5281/zenodo.24748233)

Cite the version you used and the method or benchmark sources relevant to your experiment. [Citation metadata](CITATION.cff) · [Research references](docs/references.md)

## License and notices

A license has yet to be specified for the original VarBayes-Sindy code. The PySINDy-derived portions carry the upstream MIT notice, which is included in the repository and built distributions. [PySINDy MIT notice](LICENSES/PySINDy-MIT.txt) · [Third-party notices](THIRD_PARTY_NOTICES.md)
