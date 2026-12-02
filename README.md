# SINDy VI

Version 1.0.0 · Private review draft

SINDy VI identifies sparse ordinary differential equations from a library of candidate terms and observed or estimated state derivatives. Standard variational inference (VI) approximates the coefficient and scale posterior in Pyro. Collapsed VI integrates out the coefficients while fitting the scales, then draws coefficients from the conditional Gaussian distribution. Both methods return joint coefficient draws in physical units.


### What you can reproduce

- Fit six synthetic dynamical systems and compare the selected terms with the known equations.
- Pass joint coefficient draws through the learned ODE to examine how coefficient uncertainty affects forecasts.
- Compare standard VI, collapsed VI, marginal Hamiltonian Monte Carlo, and sequentially thresholded least squares (STLSQ) on matched Lorenz data. The release includes clean and noisy cases and a residual-floor sensitivity check. [Verification report](docs/verification.md)

These experiments evaluate a derivative-regression likelihood conditional on the chosen feature matrix. The same measurement error can affect both the feature matrix and estimated derivatives. The wake example provides an interface for reduced coordinates and has been tested on analytic transients. [Experiment guide](docs/experiments.md)

## Install and run

The examples were verified with Python 3.11. Run these commands from the release root. The editable install makes the package available to both the command-line examples and the notebook.

```sh
python -m pip install -e ".[notebook]"
python -m sindy_vi.examples.ex_LV --collapsed-vi --guide student-t --noise 0 --smoothing-window 0 --exact-derivatives --no-show-posterior-trajectories --show-diagnostics
python -m unittest discover -s tests -v
```

Launch the notebook with `python -m jupyterlab notebooks/LV_example.ipynb` in the same environment. Add `--steps 10` to the CLI example for a smoke test. Use the full budget to assess the fit.

To run the IDE example, open the repository root in your editor, select the project interpreter, and run `run_lv.py`. The launcher sets a state measurement noise SD of 0.10, uses an 11-sample smoothing window, and fits collapsed VI with the horseshoe prior. The clean CLI example above uses exact derivatives, so both the noise and smoothing settings are zero. [LV launcher](run_lv.py)

## Repository contents

| Location | Contents |
|---|---|
| [sindy_vi](sindy_vi/) | Optimizer, priors and guides, regression preprocessing, trajectory integration, diagnostics and the independent Student-t posterior reference |
| [sindy_vi/examples](sindy_vi/examples/) | Six synthetic ODEs, shared experiment setup and a two-mode cylinder-wake POD data interface |
| [sindy_vi/benchmarks](sindy_vi/benchmarks/) | Paired LV/Lorenz runs, Lorenz VI–HMC comparison, prior/guide sweeps, calibration and scaling studies |
| [notebooks](notebooks/) | Executable Lotka–Volterra walkthrough |
| [tests](tests/) | Optimizer contracts, independent numerical identities, regression and entry-point checks |
| [docs](docs/) | Experiment commands, source and data-flow reference, and release verification |
| [results](results/) | JSON supporting the matched Lorenz experiments and wide-design numerical check |

## Examples

Run `python -m sindy_vi.examples.ex_Lorenz --help` to see the shared options and `python -m sindy_vi.benchmarks.sweep --defaults` to regenerate this table. The score endpoint belongs to the held-out evaluation grid. The plot endpoint controls how far the posterior trajectories are integrated.

| Example | Steps | State noise SD | Smoothing window | CLI prior | Score end | Plot end |
|---|---:|---:|---:|---|---:|---:|
| LV | 2000 | 0.05 | 11 | Horseshoe | 30 | 45 |
| Lorenz | 5000 | 0 | 0 | Horseshoe | 5 | 10 |
| VDPo | 3000 | 0.02 | 0 | Horseshoe | 20 | 40 |
| DDo | 5000 | 0 | 0 | StudentT | 10 | 10 |
| DNP | 5000 | 0.05 | 0 | StudentT | 30 | 30 |
| FN | 5000 | 0.01 | 0 | StudentT | 120 | 120 |

The example modules use standard VI by default. The LV CLI defaults to a horseshoe prior and matching custom guide. The Python `ex_LV.run()` default of `guide="auto"` pairs a Student-t prior with a multivariate normal guide. With collapsed VI, the LV `guide` option selects the prior. The supported collapsed families are horseshoe, Student-t, and Laplace. Use `--data-seed` and `--inference-seed` to control measurement noise and optimizer randomness independently.

## Python interface

```python
from sindy_vi.examples.ex_Lorenz import run

model, report, t, observed, heldout = run(
    collapsed_vi=True, data_seed=11, inference_seed=101,
    show_diagnostics=True, show_posterior_trajectories=False, diagnostic_draws=32,
)
draws = model.optimizer.sample_posterior(200, random_state=17)
```

Import `SBR_VI` from `sindy_vi` to fit a feature matrix directly with `SBR_VI(...).fit(Theta, derivatives)`. The matrix has one column per candidate term and the target array has one column per equation. `posterior_mean_coef_` contains the unthresholded mean. `sparse_coef_` contains the thresholded mean, while `debiased_coef_` contains the optional least-squares refit. `beta_samples` retains the joint, unthresholded draws used for coefficient and trajectory uncertainty.

The likelihood uses a common derivative residual standard deviation (SD). Set positive `residual_scales` to specify fixed equation-relative multipliers. `equation_sigma_samples_` contains the corresponding SD for each draw and equation. To simulate additional state measurement noise during forecast processing, pass `observation_sigma` to `integrate_coefficient_draws()`.

An exact derivative target can lie in the span of the feature matrix. For that control, use a justified positive `sigma_floor` in derivative units and report sensitivity to its value. When features and finite-difference targets come from the same noisy states, measurement errors affect both the design and the targets. The reported intervals are conditional on the design and the chosen likelihood. Repeated simulations can assess coverage over the full observation pipeline.

## Methods and related work

The feature-library formulation comes from Brunton, Proctor, and Kutz's SINDy method. PySINDy supplies the regression interface and tools for feature construction, differentiation, and the STLSQ baseline. UQ-SINDy and VINDy provide the closest context for sparse Bayesian and variational equation discovery. This release focuses on the implementation of standard and collapsed inference for derivative regression and on comparing them under matched conditions. [Research references](docs/references.md)

## Citation

> Ghorbanpoor, Alireza. *SINDy VI* (version 1.0.0) [Software].

Cite the version you used and include the method or benchmark papers relevant to your experiment. [Citation metadata](CITATION.cff) · [Research references](docs/references.md)

## License and notices

The project-wide license for the original SINDy VI contributions is pending review. The PySINDy copyright and MIT notice are supplied with the software attribution. [Third-party notices](THIRD_PARTY_NOTICES.md)

The data-flow guide follows an LV run through the implementation. The experiment guide documents reproducible commands and the cylinder-wake input format. [Data-flow reference](docs/data_flow.md) · [Experiments](docs/experiments.md)
