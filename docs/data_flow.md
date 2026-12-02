# SINDy VI 1.0.0 data-flow and code reference

This guide follows the v1.0.0 code. Paths are relative to the release root. Run code from the repository root with the project interpreter. Small iteration budgets check the interface. Use a suitable budget to assess fit quality or posterior uncertainty.

- [Start here with Lotka–Volterra](#start-here-with-lotkavolterra)
- [Example scripts and shared data preparation](#example-scripts-and-shared-data-preparation)
- [Optimizer, priors and guides](#optimizer-priors-and-guides)
- [Prediction, diagnostics and reference posterior](#prediction-diagnostics-and-reference-posterior)
- [Wake model and benchmark scripts](#wake-model-and-benchmark-scripts)
- [Test scripts, notebook and package entry points](#test-scripts-notebook-and-package-entry-points)

## Start here with Lotka–Volterra

```mermaid
flowchart TD
    A["run_lv.py"] -->|"Run settings and optimizer overrides"| B["ex_LV.py · run"]
    B -->|"Ground-truth ODE, time grid and initial states"| C["example_utils.py · prepare_experiment"]
    C -->|"Noisy observations"| D["preprocessing.py · Savitzky–Golay"]
    D -->|"Smoothed training states"| E["PySINDy · finite differences and feature library"]
    B -->|"Library and optimizer settings"| F["example_utils.py · fit_experiment"]
    E -->|"Training states and estimated derivatives"| F
    F -->|"Feature matrix and derivative targets"| G["sbr_vi.py · SBR_VI"]
    G -->|"Scaled regression and horseshoe prior"| H["collapsed_vi.py"]
    H -->|"Joint coefficient draws, residual scales and conditional means"| G
    G -->|"Fitted PySINDy model"| I["ex_LV.py · plot, score and return"]
    C -->|"Clean held-out trajectory"| I
    I -->|"Model, metrics, times, observations and held-out truth"| A
```

The packaged IDE launcher sets `noise=0.1`, `smoothing_window=11` and `exact_derivatives=False`. The fit uses 2,000 updates, `guide="horseshoe"` with collapsed VI, a 0.05 coefficient cutoff and 500 posterior draws. Forecast plotting is on and diagnostics are off. The plot still integrates the draws and `metrics` is `{}`. `model.print()` displays the sparse posterior-mean equation.

| Object in the LV run | Example shape | Producer and consumer |
|---|---|---|
| `times` | `(601,)` | `ex_LV.py` sets the training and scoring grid from 0 to 30. The posterior forecast has a separate default endpoint of 45. |
| `observed`, `training` | Each `(601, 2)` | `prepare_experiment()` creates raw noisy observations and smoothed training states. `run()` returns `observed`. The model fits `training`. |
| `derivatives` | `(601, 2)` | PySINDy finite differences estimate prey and predator rates from the smoothed training states. |
| Feature matrix `Θ` | `(601, 6)` | PySINDy evaluates `1, x0, x1, x0^2, x0 x1, x1^2`. The optimizer regresses the derivative targets on these columns. |
| `beta_samples` | `(500, 2, 6)` | One full coefficient matrix per draw. Each is used together when forecasting. |
| `sigma_samples` | `(500,)` | Effective derivative residual SD draws, including the floor. Equation-specific SDs are available as `equation_sigma_samples_`. |
| `posterior_mean_coef_`, `sparse_coef_` | Each `(2, 6)` | The full mean and the thresholded equation are both stored by `SBR_VI`. |
| `heldout` | `(601, 2)` | Clean reference from initial state `(7, 3)`. The training simulation starts at `(10, 5)`. |

At the training initial state, the true LV derivative is `[-5, 5]` and the feature row is `[1, 10, 5, 100, 50, 25]`. The true prey equation uses `x0 - 0.3*x0*x1`, so the row gives `10 - 0.3*50 = -5`. The fitted design row is evaluated at the measured and smoothed state.

## Example scripts and shared data preparation

All six synthetic example scripts use this same callable structure. The module-specific state, physical terms, library and CLI examples are in the table below.

```mermaid
flowchart TD
    A["main or IDE launcher"] -->|"Parsed options or keyword arguments"| B["System run"]
    C["System rhs"] -->|"Derivative at each requested state"| D["Simulator and data preparation"]
    B -->|"Initial states and measurement settings"| D
    D -->|"Training states and derivatives"| E["Shared fit_experiment"]
    D -->|"Held-out truth"| F["Shared plots and diagnostics"]
    E -->|"Fitted model and posterior"| F
    F -->|"Metrics"| B
    E -->|"Fitted model"| B
```

In the Python examples below, import the module with `from sindy_vi.examples import ex_LV as ex`, replacing `ex_LV` with the filename stem. For the CLI examples, prefix the command fragment with `python -m sindy_vi.examples.` and append `--steps 5 --no-show-posterior-trajectories`. For instance, `python -m sindy_vi.examples.ex_LV --guide horseshoe --steps 5 --no-show-posterior-trajectories` calls that module's `main()`. All six `run()` functions return `(model, metrics, times, observed, heldout)`.

| Script | `rhs(t, state)` example and library | `run()` example | `main()` command fragment |
|---|---|---|---|
| `examples/ex_LV.py` | `rhs(0, [10, 5]) → [-5, 5]`. Prey/predator with a quadratic polynomial library. | `ex.run(steps=5, noise=0, smoothing_window=0, exact_derivatives=True, collapsed_vi=True, guide="horseshoe", show_posterior_trajectories=False)` | `ex_LV --guide horseshoe` |
| `examples/ex_Lorenz.py` | `rhs(0, [1, 2, 3]) → [10, 23, -6]`. Three states and a quadratic polynomial library. | `ex.run(steps=5, noise=0, exact_derivatives=True, show_posterior_trajectories=False)` | `ex_Lorenz --noise 0` |
| `examples/ex_DDo.py` | `rhs(0, [1, 0]) → [0, -6]`. Damped Duffing displacement and velocity with cubic stiffness. Cubic polynomial library. | `ex.run(steps=5, noise=0, show_diagnostics=True, show_posterior_trajectories=False)` | `ex_DDo --show-diagnostics` |
| `examples/ex_DNP.py` | `rhs(0, [0, 2]) → [2, -0.5]`. Pendulum angle and angular velocity. Linear polynomial plus first-harmonic Fourier library. | `ex.run(steps=5, noise=0, smoothing_window=0, show_posterior_trajectories=False)` | `ex_DNP --noise 0` |
| `examples/ex_FN.py` | `rhs(0, [0, 0]) → [0.5, 0.056]`. Cubic polynomial library for voltage and recovery. | `ex.run(steps=5, noise=0, show_coefficient_distributions=True, show_posterior_trajectories=False)` | `ex_FN --noise 0` |
| `examples/ex_VDPo.py` | `rhs(0, [1, 1]) → [1, -1]`. Van der Pol displacement and velocity with nonlinear damping. Cubic polynomial library. | `ex.run(steps=5, noise=0, collapsed_vi=True, show_posterior_trajectories=False)` | `ex_VDPo --collapsed-vi` |

### `examples/example_utils.py`

```mermaid
flowchart TD
    A["System RHS and two initial states"] --> B["simulate_trajectory"]
    B -->|"Clean training trajectory"| C["Add noise and preprocess"]
    B -->|"Clean held-out trajectory"| D["ExperimentData"]
    C -->|"Observed and smoothed states"| E["Exact RHS or finite differences"]
    E -->|"Derivative targets"| D
    C -->|"Both training state arrays"| D
    D -->|"Smoothed states and derivatives"| F["fit_experiment"]
    F -->|"Fitted model"| G["show_example_plots and resolved_settings"]
    D -->|"Held-out trajectory"| G
```

Run this setup to create the shared objects used throughout the examples.

```python
import numpy as np
import pysindy as ps
from sindy_vi.examples import ex_LV
from sindy_vi.examples.example_utils import (
    ExperimentData, fit_experiment, prepare_experiment, resolved_settings,
    show_example_plots, simulate_trajectory,
)

t = np.linspace(0, 5, 101)
train_y0, test_y0 = (10, 5), (7, 3)
clean = simulate_trajectory(ex_LV.rhs, train_y0, t)
data = prepare_experiment(
    ex_LV.rhs, train_y0, test_y0, t,
    noise=0.05, data_seed=11, exact=False, window=11, order=2,
)
assert isinstance(data, ExperimentData)
options = {
    "collapsed_vi": True, "num_steps": 20, "sigma_floor": 0.005,
    "vi_kwargs": {"num_samples": 30},
}
library = ps.PolynomialLibrary(degree=2)
model = fit_experiment(data, t, library, options, overrides={"threshold": 0.05})
settings = resolved_settings(model.optimizer)
```

| Function or class | What goes in and comes out |
|---|---|
| `simulate_trajectory()` | `(ex_LV.rhs, (10, 5), t)` → clean state array `(101, 2)`. SciPy integrates the supplied true ODE. |
| `ExperimentData` | Holds `observed`, `training`, `heldout`, `derivatives` and `differentiate`. For example, `data.observed[0]` is the raw observation and `data.training[0]` is its smoothed counterpart. |
| `prepare_experiment()` | True ODE, two initial states, grid and noise settings → `ExperimentData`. Set `exact=True, noise=0, window=0` to evaluate true rates. |
| `fit_experiment()` | Data, time, library and optimizer options → fitted `pysindy.SINDy`. `overrides={"vi_kwargs": {"num_samples": 60}}` merges that field with existing VI settings. |
| `show_example_plots()` | `show_example_plots(model, t, test_y0, data.heldout, ("Prey", "Predator"), show_coefficient_distributions=False, show_posterior_trajectories=False, diagnostic_draws=4)` returns numerical trajectory diagnostics without opening a plot. |
| `resolved_settings()` | `resolved_settings(model.optimizer)["prior"]` gives the fitted prior name. The returned dictionary also carries optimizer settings, draw count and run timings. |

### `preprocessing.py`

```mermaid
flowchart TD
    A["Observed states on a time grid"] --> B{"Derivative workflow"}
    B -->|"Pointwise rates"| C["smooth_training_states"]
    C -->|"Smoothed or raw states"| D["Finite differences and feature evaluation"]
    B -->|"Weak regression"| E["Feature evaluation on states"]
    E -->|"States, feature rows and grid"| F["weak_regression"]
    D --> G["Regression design and derivative targets"]
    F -->|"Window-integrated rows and targets"| G
```

- `smooth_training_states(data.observed, window=11, times=t)` returns a state matrix of the same shape. `window=0` uses the raw observations. A positive window is odd, at least five, and uses uniformly spaced timestamps if times are supplied.
- `weak_regression(clean, library.transform(clean), t, width=15)` returns a reduced design and derivative targets integrated over weak windows. The derivative acts on a compact test function. Optional `residual_covariance` is a covariance over the windows and whitens both output arrays. This path is used by the trajectory calibration benchmark.

## Optimizer, priors and guides

### `sbr_vi.py`

```mermaid
flowchart TD
    A["Feature matrix Θ and derivative targets"] --> V["SBR_VI.fit · validate and initialize"]
    V --> N["numerics.py · scale feature columns"]
    N --> B{"Inference backend"}
    P["priors.py · prior family and hyperparameters"] --> B
    B -->|"collapsed_vi=True"| C["collapsed_vi.py · fit scales and sample coefficients"]
    B -->|"collapsed_vi=False"| D["Pyro likelihood and guides.py"]
    C -->|"Physical coefficient draws and conditional means"| E["_store_posterior"]
    D -->|"Physical coefficient draws and mean estimate"| E
    E --> S["Raw draws, posterior means, sparse coefficients and support"]
    S --> U["Prediction, plots and equation listing"]
```

```python
import numpy as np
from sindy_vi import SBR_VI

s = np.linspace(-1.0, 1.0, 41)
theta = np.column_stack((np.ones_like(s), s))
rates = (1.0 - 0.5 * s)[:, None]
opt = SBR_VI(
    collapsed_vi=True, sigma_floor=0.02, num_steps=20,
    vi_kwargs={"num_samples": 30}, random_state=11,
)
opt.set_params(threshold=0.05).fit(theta, rates)
draws = opt.sample_posterior(num_samples=8, random_state=21)
assert draws["beta"].shape == (8, 1, 2)
assert draws["sigma"].shape == (8,)
```

| Symbol | Role and worked example |
|---|---|
| `SBR_VI` / `__init__()` | Creates the PySINDy-compatible optimizer. The snippet supplies a two-feature design directly. A PySINDy model can instead construct this design from states and a feature library. |
| `set_params()` | `opt.set_params(threshold=0.05)` updates the setting and returns the estimator. Fit again to apply a new threshold to its fitted coefficients. |
| `_validate()` | Called by `fit()`. A setting such as `sigma_floor=-0.01` raises a configuration error before training. |
| `fit()` | `opt.fit(theta, rates)` triggers scaling, fitting and posterior storage. `theta` is samples × features. `rates` is samples × derivative equations or a 1D vector for one equation. |
| `_reduce()` | On input `(41, 2)` and `(41, 1)`, scales the columns, records rank and conditioning, and dispatches the chosen backend. |
| `_pyro_model()` | In standard VI, an example coefficient vector `[1, -0.5]` predicts rates `1 - 0.5*s`. The model observes the target through a Gaussian likelihood using the effective residual scale. Tall designs can use a QR projection plus the remaining orthogonal likelihood. |
| `_train()` | A standard-VI configuration `warm_up=False, num_steps=20` runs 20 updates in the custom stage. A training callback can receive `(optimizer, "custom", 20)` at the final update. |
| `_draw_posterior()` | Called by standard VI with a fitted guide and a count, for example eight. Produces eight coefficient matrices and SD draws after reversing the coefficient coordinates and feature scaling. |
| `_qr_coefficient_transform()` | With `theta` above, produces a two-feature invertible triangular map. `transform.inv(transform(b))` recovers a coefficient vector `b`. An exactly duplicated column violates the full-rank condition. |
| `_automatic_guide()` | With `guide_type="AutoNormal"` and starting coefficient locations of zero, builds a Pyro guide initialized at those locations. A supplied `init_loc_fn` can override the default initializer. |
| `_fit_collapsed()` | Called with the normalized design, derivative targets and a prior class, for example `HorseshoePrior`. Fits scales and obtains the raw `beta` draws plus conditional means. |
| `_store_posterior()` | Stores raw draws and calls `summarize_coefficients()`. A mean coefficient of `0.03` is reported as zero when the cutoff is `0.05`. |
| `sample_posterior()` | `opt.sample_posterior(8, random_state=21)` returns a dictionary with `beta` and `sigma`, with new draws from the fitted approximation. |

### `collapsed_vi.py`

```mermaid
flowchart TD
    A["Design, targets and prior settings"] --> B["CollapsedVI constructor · QR projection"]
    B --> C["fit · log-scale locations and spreads"]
    C -->|"Reparameterized scale positions"| D["_log_joint"]
    D --> E["_conditional_moments and _scale_prior"]
    E -->|"Marginal log density and derivatives"| D
    D -->|"ELBO and gradient"| C
    C -->|"Fitted scale approximation"| F["sample"]
    F -->|"Conditional Gaussian moments and normal innovations"| G["Physical coefficient draws and conditional means"]
```

```python
from sindy_vi.collapsed_vi import CollapsedVI
from sindy_vi.priors import StudentTPrior

rng = np.random.default_rng(11)
backend = CollapsedVI(
    theta, rates, np.ones(2), StudentTPrior(1, 2),
    sigma_floor=0.02, noise_rate=1.0,
)
losses, history = backend.fit(10, 0.01, {"num_particles": 2}, rng)
samples, conditional_means = backend.sample(8, rng)
assert samples["beta"].shape == conditional_means.shape == (8, 1, 2)
```

Here `theta` and `rates` are from the `SBR_VI` snippet. Normally the optimizer passes a normalized design and its physical feature scales. The direct example uses unit scales.

| Symbol | Example of data entering and leaving |
|---|---|
| `CollapsedVI` / `__init__()` | The one-target Student-t example has two coefficient-local scales and one excess residual scale. The constructor stores the projected design, targets and orthogonal residual. |
| `_initial_parameters()` | `params = backend._initial_parameters()` gives `(2, 3)` for this example. The rows are guide locations and log standard deviations. |
| `_log_coefficient_variance()` | `logv = backend._log_coefficient_variance(params[0])` gives one conditional log prior variance per coefficient, shape `(1, 2)`. |
| `_conditional_moments()` | `mean, sd, vt, remaining, *stats = backend._conditional_moments(logv, 0.1)` gives the Gaussian mean, prior SDs, thin right singular vectors, contraction factors and statistics for the likelihood and gradient. |
| `_innovation()` | `backend._innovation(np.ones((1, 2)), sd, vt, remaining)` maps a unit-space innovation into coefficient space. Sampling calls it with a standard-normal innovation. |
| `_gaussian_conditional()` | `m, F = backend._gaussian_conditional(logv, 0.1)` returns the coefficient mean and a covariance factor. For equation zero, `F[0].T @ F[0]` gives its conditional covariance. |
| `_scale_prior()` | `backend._scale_prior(params[0], np.zeros((1, 2)))` returns the scale-prior log density and a gradient. The zero input removes the variance-gradient contribution in this example. |
| `_log_joint()` | `backend._log_joint(params[0])` evaluates the marginalized joint density and its log-scale gradient. The Lorenz HMC adapter also calls it. |
| `_elbo()` | `backend._elbo(params, rng.standard_normal((4, backend.n_scales)))` returns a scalar ELBO estimate and a gradient in the shape of `params`. |
| `fit()` | Ten updates in the snippet return the loss trace and parameter history and store the fitted scale approximation. |
| `sample()` | Eight scale draws become eight residual SDs, eight coefficient matrices and eight conditional mean matrices. The conditional means provide a lower-noise point estimate. |

### `priors.py` and `guides.py`

```mermaid
flowchart TD
    A["Prior configuration"] --> B["priors.py · distributions for coefficients and scales"]
    B -->|"Prior sample sites"| M["sbr_vi.py · Gaussian derivative model"]
    A -->|"Scale-mixture hyperparameters"| K["collapsed_vi.py · marginalize coefficients"]
    C["Guide configuration"] --> D["guides.py · automatic or custom approximation"]
    D -->|"Learned draws at matching sites"| E["Pyro SVI"]
    M -->|"Observed rates and log density"| E
    E -->|"Optimized guide parameters"| D
```

This snippet checks the coefficient shape of a prior and its matching custom guide.

```python
import pyro
import torch
from sindy_vi.priors import HorseshoePrior
from sindy_vi.guides import HorseshoeGuide

prior = HorseshoePrior(2, 6, sparsity_coef_tau0=0.01)
prior_trace = pyro.poutine.trace(prior).get_trace()
assert prior_trace.nodes["beta"]["value"].shape == (2, 6)
with pyro.get_param_store().scope():
    approx = HorseshoeGuide(2, 6, init_scale=0.02)
    draw = approx(torch.zeros((4, 6)), torch.zeros((4, 2)))
    assert draw["beta"].shape == (2, 6)
```

| `priors.py` symbol | Example and output |
|---|---|
| `HorseshoePrior` / `__init__()` / `forward()` | `HorseshoePrior(2, 6)()` draws a `(2, 6)` coefficient matrix. A trace exposes global `tau`, slab `c_sq` and local `lambda` scales. |
| `StudentTPrior` / `__init__()` / `forward()` | `StudentTPrior(2, 6, student_t_df=4, student_t_scale=0.15)()` draws heavy-tailed, zero-centered coefficients. |
| `LaplacePrior` / `__init__()` / `forward()` | `LaplacePrior(2, 6, laplace_scale=0.15)()` draws zero-centered double-exponential coefficients. |
| `SpikeSlabPrior` / `__init__()` / `forward()` | `SpikeSlabPrior(2, 6, p_slab=0.2)()` draws from a narrow continuous spike and a wider slab. The untransformed path has an enumerable `z` site. The transformed path marginalizes this mixture indicator. |
| `_sample_coefficients()` | Internally, a scalar `pyro.distributions.Normal(0., 1.)` with shape `(2, 6)` and no transform gives a `beta` site under the target and feature plates. A transform instead wraps a matrix of draws in QR coordinates. |
| `_sample_reg_horseshoe()` | A global scale `0.1` and slab variance `4.0` with shape `(2, 6)` define conditional coefficient scales after drawing twelve local shrinkage variables. |

| `guides.py` symbol | Example and output |
|---|---|
| `make_autoguide()` | `make_autoguide(opt._pyro_model, "AutoNormal")` creates a guide for a configured standard-VI optimizer's Pyro model. Other names include `AutoDelta`, `AutoMultivariateNormal` and `AutoLowRankMultivariateNormal`. |
| `_CoefficientGuide` / `__init__()` | Shared base configures dimensions, optional initial location and scale, and event layout. `StudentTGuide(2, 6, init_scale=0.02)` uses this constructor. |
| `_CoefficientGuide.coefficient_parameters()` | In a fresh Pyro parameter scope, a guide with two equations and six features registers two `(2, 6)` tensors for locations and positive scales. |
| `_CoefficientGuide.sample_coefficients()` | Given a normal distribution with `(2, 6)` locations and scales, samples the matching `beta` site under plates or as a matrix event. |
| `_CoefficientGuide.sample_sigma()` | Samples a positive excess derivative SD from the guide's lognormal approximation. The optimizer adds the configured floor when reporting the effective SD. |
| `HorseshoeGuide.forward()` | The snippet returns `beta`, `tau`, `c_sq`, `lambda` and `sigma`. |
| `StudentTGuide.forward()` | Calling `StudentTGuide(2, 6)(x, y)` gives Student-t `beta` and `sigma` sites. This custom guide has its own fixed coefficient degrees of freedom. |
| `LaplaceGuide.forward()` | Calling `LaplaceGuide(2, 6)(x, y)` gives Laplace `beta` and `sigma` sites. |
| `SpikeSlabGuide.forward()` | Calling `SpikeSlabGuide(2, 6)(x, y)` gives normal `beta`, Gamma slab precision `tau` and `sigma`. The guide leaves the discrete choice to the model. |

For the four `forward()` examples use tensors `x=torch.zeros((4, 6))` and `y=torch.zeros((4, 2))`. Run each in its own Pyro parameter scope as in the horseshoe snippet.

### `numerics.py`

```mermaid
flowchart TD
    A["Feature matrix"] --> B["scale_feature_columns"]
    B -->|"Normalized features and scales"| C["Regression and coefficient unit conversion"]
    C -->|"Mean samples in physical units"| D["summarize_coefficients"]
    D -->|"Mean, sparse mean and support"| E["Reported equations"]
    C -->|"Mean coefficients and separate validation data"| F["select_effect_threshold"]
    F -->|"Selected effect cutoff and support"| E
```

| Symbol | Example and output |
|---|---|
| `scale_feature_columns()` | `z, scales = scale_feature_columns(theta)`. The intercept column of ones keeps scale one. `z @ normalized_beta.T` equals `theta @ physical_beta.T` when `physical_beta = normalized_beta / scales`. |
| `summarize_coefficients()` | `summarize_coefficients(np.array([[[0.02, 1.0]], [[0.04, 1.2]]]), 0.05)` yields mean `[[0.03, 1.1]]`, sparse mean `[[0, 1.1]]` and mask `[[False, True]]`. |
| `select_effect_threshold()` | `select_effect_threshold(np.array([[1., -0.5]]), theta[:21], theta[21:], rates[21:], [0.0, 0.1, 1.0], [1.0])` returns the selected dimensionless cutoff, validation error, coefficients and support. Use an independent trajectory for a scientific validation study. The ordinary LV run uses the fixed coefficient cutoff. |

## Prediction, diagnostics and reference posterior

### `prediction.py`

```mermaid
flowchart TD
    L["Fitted feature library"] --> E["_feature_evaluator"]
    E -->|"Features at one state"| R["Local rhs · coefficients times features"]
    B["Unthresholded draws or one sparse coefficient matrix"] --> R
    R --> S["SciPy solve_ivp · one solve per draw"]
    T["Initial state and forecast grid"] --> S
    S -->|"Paths, partial paths and failures"| F["forecast_summary"]
    F -->|"Pointwise quantiles and surviving draw counts"| O["Plotting or benchmark report"]
```

```python
from sindy_vi.prediction import integrate_coefficient_draws, forecast_summary

posterior = model.optimizer.sample_posterior(8, random_state=42)
paths, failures = integrate_coefficient_draws(
    posterior["beta"], model.feature_library, test_y0, t, allow_failed=True,
)
summary = forecast_summary(paths, failures, t)
assert paths.shape == (8, 101, 2)
```

| Symbol | Example and output |
|---|---|
| `_feature_evaluator()` | For the fitted LV polynomial library, evaluating `[10, 5]` gives `[1, 10, 5, 100, 50, 25]`. Polynomial, Fourier and concatenated libraries have optimized branches. Other libraries fall back to `transform()` on one state. |
| `_feature_evaluator.evaluate_fourier()` | The inner evaluator for a fitted `FourierLibrary(n_frequencies=1)` computes the sine and cosine of each state. The pendulum library concatenates these with linear polynomial terms. |
| `integrate_coefficient_draws()` | Eight coefficient matrices and one initial state give eight paths on the same time grid. `allow_failed=True` preserves each available path prefix and returns failure details. `observation_sigma=0.05` adds state measurement noise after integration. |
| `integrate_coefficient_draws.rhs()` | For the exact LV coefficient matrix and state `[10, 5]`, the inner function multiplies the feature row by the matrix and returns `[-5, 5]` to the solver. Each solve closes over one joint draw. |
| `forecast_summary()` | `summary["available_draws"][0]` counts the draws with finite states at the first time. The dictionary also includes failure probability, pointwise 2.5%, 50% and 97.5% quantiles and sensitivity to draw count. |

The posterior residual SD is in derivative units. Optional `observation_sigma` controls separate noise on the output state measurements.

### `utils.py` and `examples/physics.py`

```mermaid
flowchart TD
    M["Fitted model and posterior"] --> Q["Coefficient and trajectory plots"]
    Q <-->|"Coefficient draws and integrated paths"| P["prediction.py"]
    M --> D["example_diagnostics"]
    H["Held-out trajectory, true RHS and true terms"] --> D
    D -->|"Point equation and clean reference"| C["evaluate_heldout_fit"]
    C <-->|"Trajectory and physical metrics"| K["examples/physics.py"]
    D -->|"Training features and rate targets"| B["fit_diagnostics"]
    B <-->|"Optional Student-t interval comparison"| R["lv_reference.py"]
    Q -->|"Integration counts when requested"| D
```

The calls below use `model`, `data` and `t` from the shared preparation snippet. A plot function returns a Matplotlib figure you can display in your IDE or save with `fig.savefig(...)`.

| Symbol | Example and output |
|---|---|
| `fit_diagnostics()` | `fit_diagnostics(model, data.training, data.derivatives)` fits an independent STLSQ baseline and reports point estimates and posterior summaries. Pass the states that actually entered the fit. |
| `evaluate_heldout_fit()` | `scores, truth = evaluate_heldout_fit(model, ex_LV.rhs, t, test_y0, data.heldout, ex_LV.TRUE_COEFFICIENTS, system="lv")` scores derivative error, selected terms and held-out trajectory behavior, and aligns true coefficients with library columns. |
| `example_diagnostics()` | `example_diagnostics(model, data.training, data.derivatives, run_info={"system": "lv"}, rhs=ex_LV.rhs, times=t, heldout=data.heldout, coefficients_by_term=ex_LV.TRUE_COEFFICIENTS, plot_metrics={})` combines physical, regression and run information. |
| `plot_coefficient_distributions()` | `fig = plot_coefficient_distributions(model.optimizer.beta_samples, model.get_feature_names(), ["Prey", "Predator"])` creates a coefficient histogram grid. |
| `plot_posterior_trajectories()` | `fig, (low, median, high), failures = plot_posterior_trajectories(posterior["beta"], model.feature_library, test_y0, t, reference=data.heldout, thresholded_coefficients=model.optimizer.sparse_coef_)` plots the draw ensemble and overlays the sparse point forecast. |
| `orbit_metrics()` | `orbit_metrics("lv", model, t, data.heldout, data.heldout)` uses the clean path as a sanity check for positivity and drift of the LV first integral. In a fit report, `path` is the fitted rollout if integration completed. |

The system-specific branches in `orbit_metrics()` use the following data.

| System key | Physical input and example result |
|---|---|
| `"lv"` | Positive prey and predator trajectories give `positive` and the maximum drift of the first integral. |
| `"lorenz"` | Original and reflected states check symmetry of the learned field. Trajectories provide lobe occupancy, state statistics and first-unit RMSE when available. |
| `"ddo"` | Displacement, velocity and model derivatives give the energy balance error on the reference and over sampled amplitudes. |
| `"dnp"` | Five test angles with zero angular velocity give restoring-acceleration errors, using the known gravity term as the reference. |
| `"vdpo"` | State peaks give period and late-cycle amplitude. A perturbed start tests return toward the reference limit cycle when a reference period is available. |
| `"fn"` | Voltage peaks give timing and period. Fitted recovery derivatives evaluated along the reference slow nullcline provide the nullcline error. |

### `lv_reference.py`

```mermaid
flowchart TD
    A["Scaled full-rank design, rate targets and Student-t parameters"] --> B["student_t_posterior_reference"]
    B -->|"Proposed residual scales and regression coefficients"| W["_weighted_quantiles"]
    P["Student-t prior densities"] -->|"Normalized importance weights"| W
    W -->|"Reference interval endpoints"| C["compare_intervals"]
    B -->|"Effective sample size"| D["Fit diagnostics"]
    V["Variational interval endpoints"] --> C
    C -->|"Endpoint differences and agreement flags"| D["Fit diagnostics"]
```

| Symbol | Example and output |
|---|---|
| `student_t_posterior_reference()` | In the exact LV example, call `ex_LV.run(noise=0, smoothing_window=0, exact_derivatives=True, guide="student-t", collapsed_vi=True, posterior_reference=True, show_diagnostics=True, show_posterior_trajectories=False)`. It passes its scaled design and Student-t parameters to the reference. The reference returns marginal coefficient intervals, a residual-SD interval and effective sample size. It requires a full-rank design, positive residual degrees of freedom and positive floor, and checks the importance weights. |
| `_weighted_quantiles()` | Draws `np.array([0., 1., 2.])` with normalized weights `np.array([0.1, 0.2, 0.7])` give weighted lower, median and upper quantiles via the weighted CDF. |
| `compare_intervals()` | `compare_intervals(np.array([0., 1., 2.]), np.array([0.2, 1., 1.8]))` reports agreement, both input triplets and the VI-minus-reference distances. Agreement uses the median location and width rules in this helper. |

## Wake model and benchmark scripts

### `examples/cylinder_wake.py`

```mermaid
flowchart TD
    A["NPZ · time, train, heldout, coordinates and provenance"] --> B["run · validate and load two-mode trajectories"]
    B -->|"Training trajectories"| T["terms and numerical differentiation"]
    T -->|"Four-column design and flattened rates"| F["SBR_VI · collapsed fit"]
    F -->|"Coefficient draws"| C["cycle_properties"]
    F -->|"Mean coefficients"| S["score_trajectory"]
    B -->|"Held-out trajectories"| S
    C --> R["Result dictionary"]
    S --> R
    R -->|"JSON on stdout"| M["main"]
```

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from sindy_vi.examples import cylinder_wake as wake

wake_t = np.linspace(0, 8, 401)

def synthetic_path(r0):
    radius = 1 / np.sqrt(1 + (r0**-2 - 1) * np.exp(-2 * wake_t))
    return radius[:, None] * np.column_stack(
        (np.cos(2 * wake_t), np.sin(2 * wake_t))
    )

with TemporaryDirectory() as work:
    fixture = Path(work) / "wake.npz"
    np.savez(
        fixture, time=wake_t,
        train=np.stack([synthetic_path(0.2), synthetic_path(1.3)]),
        heldout=np.stack([synthetic_path(0.55)]),
        coordinates="normalized two-mode coordinates",
        provenance="analytic Stuart–Landau example",
    )
    result = wake.run(fixture, steps=15, draws=16)
```

| Symbol | Example and output |
|---|---|
| `terms()` | `wake.terms(np.array([[1., 0.]]))` gives shape `(1, 2, 4)`. Its columns are the state, its 90-degree rotation, and the two versions multiplied by squared amplitude. |
| `cycle_properties()` | `wake.cycle_properties(np.array([[1., 2., -1., 0.]]))` describes a stable cycle of radius 1 and frequency `1/π` in cycles per unit time. Coefficient order is `[μ, ω, a, b]`. |
| `cycle_properties.interval()` | Internally, one supported amplitude `[1.]` yields `[1., 1., 1.]`. An empty set of cycle draws yields `None` for a conditional interval. |
| `score_trajectory()` | `wake.score_trajectory(wake_t, synthetic_path(0.55), np.array([1., 2., -1., 0.]))` integrates from the held-out initial state and returns completion, late amplitude, frequency and state RMSE. |
| `score_trajectory.field()` | For state `[1, 0]` and coefficients `[1, 2, -1, 0]`, returns `[0, 2]` to the ODE solver. |
| `score_trajectory.late_metrics()` | For the late part of a unit-radius circle with angular rate 2, returns amplitude near 1 and frequency near `1/π`. |
| `run()` | The fixture above has two training trajectories and one held-out trajectory. The returned dictionary includes source identity, fit settings and physical predictions. Use real paired POD time series with consistent coordinates for a wake analysis. |
| `main()` | `python -m sindy_vi.examples.cylinder_wake wake.npz --steps 15 --draws 16` reads an existing fixture and prints the results as JSON. |

### `benchmarks/benchmark.py`

```mermaid
flowchart TD
    A["CLI · systems, seeds and fit budget"] --> B["main · enumerate three conditions"]
    B -->|"Exact rates or clean/noisy finite differences"| L["ex_LV.py · run"]
    B -->|"Same types of controls"| Z["ex_Lorenz.py · run"]
    L -->|"One metrics dictionary per run"| R["Combined JSON to stdout"]
    Z -->|"One metrics dictionary per run"| R
```

To exercise `main()`, run `python -m sindy_vi.benchmarks.benchmark --system lv --seeds 11 --steps 5 --draws 20 --collapsed-vi`. It emits three case records for that seed. Omitting `--system` runs both systems. Smoothing is pinned to zero for the three controls.

### `benchmarks/sweep.py`

```mermaid
flowchart TD
    A["CLI arguments"] --> B{"Defaults table requested?"}
    B -->|"Yes"| T["default_table · read example constants"]
    T -->|"Markdown table"| O["stdout"]
    B -->|"No"| G["Grid of prior, guide, noise, window and seed"]
    G -->|"Explicit optimizer overrides"| E["Selected example run"]
    E -->|"Settings and metrics"| J["One JSON file per case"]
```

- Call `default_table()` with `python -m sindy_vi.benchmarks.sweep --defaults`. It reads the CLI defaults for the installed example modules.
- Call `main()` with `python -m sindy_vi.benchmarks.sweep --system LV --families Horseshoe --guides custom --noise 0.05 --windows 0 11 --seeds 11 --steps 5 --draws 20 --output-dir results/runs/sweep-demo`. Two JSON files cover the two smoothing windows. `--defaults` prints the table and exits.

### `benchmarks/calibration.py`

```mermaid
flowchart TD
    A["Mode, data seed, inference seed and design case"] --> B["calibration_data"]
    B -->|"SBC"| P["Truth drawn from the prior"]
    B -->|"Regression"| R["Fixed coefficient truth"]
    B -->|"Trajectory"| T["Noisy LV · raw, smoothed or weak data"]
    P --> C["run_case · fit and score"]
    R --> C
    T --> C
    C -->|"Truth, inclusion, ranks and held-out rate RMSE"| S["summarize"]
    C --> J["Output JSON · run records"]
    S -->|"Coverage across datasets"| J
```

| Symbol | Example and output |
|---|---|
| `calibration_data()` | `calibration_data("regression", 11, None, 61, "complete", "fixed-design", .05, .05, 1.)` returns the design, noisy rates, known coefficient matrix, held-out design, exact held-out rates and residual SD. In `"trajectory"` mode the three LV training initial states come from `initial_seed` and the returned SD is `None`. |
| `calibration_data.competitor()` | For the correlated trajectory design, appends `x0 + 0.001*x0^2` to both the training and held-out libraries. At a state with `x0=10`, the extra feature is `10.1`. |
| `run_case()` | `run_case("regression", "collapsed", 11, 101, None, "fixed-design", "complete", args)`, with `args` supplied by the CLI, adds coefficient ranks, coverage indicators, input hashes and held-out rate error. |
| `summarize()` | `summarize([row])` accepts one or more `run_case()` records. With several inference seeds on the same dataset it first averages within that dataset, then averages across datasets, treating true active and inactive terms separately. |
| `main()` | `python -m sindy_vi.benchmarks.calibration --mode trajectory --methods raw smoothed weak --data-seeds 11 --inference-seeds 101 --samples 61 --steps 5 --draws 20 --output results/runs/calibration-demo.json` exercises both inference backends on the three data treatments. |

In `sbc` mode the coefficient ranks compare fitted draws with truth sampled from the model. In `regression` and `trajectory` modes the retained truth allows coverage and held-out prediction checks for the fixed system.

### `benchmarks/scaling.py`

```mermaid
flowchart TD
    A["CLI grid · samples, features, targets and condition number"] --> B{"Design shape"}
    B -->|"More rows than features"| T["run · Student-t reference and VI fits"]
    T -->|"Runtime and interval accuracy"| R["Result JSON"]
    B -->|"More features than rows"| W["compare_wide · one Gaussian conditional"]
    W -->|"Means, variances and timing discrepancies"| R
```

| Symbol | Example and output |
|---|---|
| `run()` | `run(100, 2, 1, 5., args)` generates a tall design, draws an importance-sampling reference, and tries the requested VI step counts until tolerance is met or budgets are exhausted. The result can also record a failed reference. |
| `compare_wide()` | `compare_wide(8, 64, 2, 100., args)` compares coefficient mean and variance differences for a shared simulated wide design. |
| `compare_wide.observation_space()` | For eight rows and 64 features, uses an eight-by-eight observation-space Cholesky solve for each target. Its outputs are coefficient means and diagonal variances of shape `(2, 64)`. |
| `compare_wide.singular_space()` | On the same input, calls `CollapsedVI._conditional_moments()` and reconstructs its marginal variances from the second moments and means. |
| `main()` | `python -m sindy_vi.benchmarks.scaling --n 8 100 --p 2 64 --k 2 --conditions 5 --steps 10 --output results/runs/scaling-demo.json` exercises both design shapes. The small step budget is for checking the interface. |

### `benchmarks/lorenz_vi_mcmc_benchmark.py`

```mermaid
flowchart TD
    A["Lorenz simulator, seed and noise condition"] --> B["RegressionData · paired arrays, truth and held-out orbit"]
    B --> V["fit_vi · standard and collapsed"]
    B --> H["MarginalModel and four HMC chains"]
    B --> L["STLSQ baseline"]
    H -->|"Scale draws, coefficient draws and mixing diagnostics"| S["score_posterior and compare_case"]
    V -->|"Checkpoint means and posterior draws"| S
    L -->|"Point coefficients"| S
    B -->|"Held-out rates and reference path"| S
    S --> J["JSON · matched scores, intervals and hashes"]
```

The fit compares algorithms using the same regression arrays. The four data cases keep clean inputs, add noise to features only, estimate derivatives from noisy observations only, or do both. The log-scale sampler uses the production marginal likelihood and restores Gaussian coefficient draws afterward.

```python
from sindy_vi.benchmarks import lorenz_vi_mcmc_benchmark as lbench

pair = lbench.make_regression_data(window=11, case="both", seed=11)
vi_rows = lbench.fit_vi(
    pair, seed=101, checkpoints=[5],
    collapsed=True, draws=20, rollout_draws=0, prior_kwargs={},
)
assert len(vi_rows) == 1
```

The adapter examples below use `design = np.asarray(pair.library.transform(pair.states))` and `m = lbench.MarginalModel(design, pair.targets, pair.sigma_floor)`. For matched HMC in the benchmark, `compare_case()` scales the columns before constructing the adapter and supplies those column scales to the sampler.

| Symbol | Example and output |
|---|---|
| `RegressionData` | `pair` bundles 601 time samples and three states, derivative targets, clean held-out states and rates, the library, true coefficients, the floor, data errors and hashes. `pair.state_hash` identifies the exact state array. |
| `rmse()` | `lbench.rmse(np.array([3., 4.]))` gives `sqrt(12.5)`. Pass residuals or prediction errors. |
| `make_regression_data()` | `lbench.make_regression_data(0, "features_only", 11)` gives noisy states for the design and exact training rates. |
| `score_posterior()` | `lbench.score_posterior(pair.truth, None, None, pair, rollout_draws=0)` scores the known coefficients as a point model. With draws supplied it also estimates intervals and can integrate a draw subset. |
| `fit_vi()` | The snippet fits collapsed VI for five steps. With `collapsed=False` and `checkpoints=[5, 10]` it trains standard VI and scores both checkpoints. |
| `fit_vi.checkpoint()` | When standard VI reaches step 5 in a two-checkpoint run, the callback captures the coefficient mean and posterior draws. It isolates the snapshot's Torch random sampling from subsequent training. |
| `MarginalModel` / `__init__()` | `m` adapts the collapsed scale target to the HMC sampler. A quadratic three-state Lorenz library has ten features, so `m.dimension` is `3 + 3*10 = 33`. |
| `MarginalModel.initialize()` | `q = m.initialize(np.random.default_rng(11), chain=0)` draws an initial 33-component log-scale position. Different chain indices change the starting values. |
| `MarginalModel.evaluate()` | `logp, grad = m.evaluate(q)` returns the marginal log density and a gradient of length 33. With `conditional_only=True` it returns the conditional coefficient mean and a covariance factor in sampling orientation. |
| `MarginalModel.validate_with_pyro()` | `m.validate_with_pyro()` compares the collapsed density with the explicit Pyro model after subtracting the coefficient conditional and applying the log-coordinate Jacobian. It also checks gradients by finite differences. |
| `refresh_global_scale()` | `lbench.refresh_global_scale(q, np.random.default_rng(12), tau0=0.01)` samples a new global scale while keeping each log global-plus-local scale fixed. Used by refined chains. |
| `refresh_global_scale.log_conditional()` | Evaluates a proposed `log(tau)`, for example `log(0.1)`, on the ridge while adjusting every local scale. The slice sampler compares this log density with its sampled height. |
| `leapfrog()` | `lbench.leapfrog(m, q, logp, grad, np.ones_like(q), 0.01, np.random.default_rng(12), False)` produces the next position, density, gradient, acceptance probability and large-energy-error flag. |
| `sample_chain()` | `lbench.sample_chain(m, np.ones(10), warmup=16, draws=16, seed=26379, chain=0, refined=False)` returns retained log-scale positions and coefficient draws, conditional means and acceptance information. Unit column scales match the direct unnormalized adapter example. |
| `mcmc_diagnostics()` | `lbench.mcmc_diagnostics(np.random.default_rng(11).normal(size=(4, 100, 2)))` computes rank-normalized split R-hat and bulk/tail effective sample sizes for two variables. |
| `mcmc_diagnostics.rank_normalized()` | Ranks each parameter across chains, converts ranks to normal scores and restores the chain × iteration × parameter layout. For example, a value near the middle rank maps near zero. |
| `fit_mcmc()` | `lbench.fit_mcmc(m, np.ones(10), pair, warmup=16, draws=16, rollout_draws=0)` runs four chains, scores the combined posterior and reports convergence diagnostics. |
| `fit_mcmc.finite()` | Converts NumPy scalar diagnostics into JSON numbers, or `None` if nonfinite. For example, `np.inf` becomes JSON `null`. |
| `compare_case()` | `lbench.compare_case(0, "clean", 11, steps=5, draws=20, warmup=16, hmc_draws=16, refine=False, rollout_draws=0)` fits all four arms and returns their scores, intervals, diagnostic records and matched input hashes. |
| `main()` | `python -m sindy_vi.benchmarks.lorenz_vi_mcmc_benchmark --case clean --seed 11 --steps 5 --draws 20 --hmc-warmup 16 --hmc-draws 16 --no-refine --rollout-draws 0 --output-dir results/runs/lorenz-demo` runs the equivalent small comparison and writes one JSON file. |

Small-chain examples show the interfaces. Use the saved chain diagnostics and an adequate sampling budget when making a posterior comparison.

## Test scripts, notebook and package entry points

### `tests/test_numerics.py`, `tests/test_inference.py` and `tests/test_release.py`

```mermaid
flowchart TD
    W["GitHub Actions or local command"] --> A["unittest discovery"]
    A --> N["test_numerics.py"]
    A --> I["test_inference.py"]
    A --> R["test_release.py"]
    N -->|"Known transforms and analytic ODEs"| Q["Assertions"]
    I -->|"Small design matrices, prior traces and posterior draws"| Q
    R -->|"Independent calculations and CLI/data fixtures"| Q
    Q -->|"Passes, failures and errors"| Z["Test runner output"]
```

Run all three with `python -m unittest discover -s tests -v`. To select one script, add `-p "test_inference.py"`, `-p "test_numerics.py"` or `-p "test_release.py"`. The test methods below are examples of how the production functions are exercised with known inputs.

| `test_numerics.py` symbol | Fixture and expected behavior |
|---|---|
| `IdentityLibrary` / `transform()` | `IdentityLibrary().transform(np.array([[2.]]))` returns the input state as the feature for a scalar ODE. |
| `NumericalTests` | `unittest.TestLoader().loadTestsFromTestCase(NumericalTests)` collects the scaling and trajectory tests. |
| `test_constant_preserved()` | A column of ones keeps its physical value after scaling. |
| `test_prediction_identity_all_draws()` | Every normalized-basis posterior draw predicts the same rates after conversion back to the physical basis. |
| `test_disabled_normalization()` | With normalization disabled, the design is unchanged and the column scales are ones. |
| `test_threshold_preserves_draws()` | A small mean is zeroed in the sparse copy while the original draws remain intact. |
| `test_latent_trajectory()` | A scalar coefficient `−1` and `x(0)=1` reproduce `exp(-t)`. |
| `test_observation_noise_explicit_reproducible()` | Zero latent dynamics with state SD `0.2` and the same seed produce the same noisy output. |
| `test_failure_not_silently_dropped()` | A deliberately failing feature library tests the exception path and the opt-in NaN/failure-report path. |
| `test_failure_not_silently_dropped.BadLibrary` / `transform()` | The local stub raises `ValueError` on a feature evaluation, allowing the test to check both integration policies. |
| `test_time_validation()` | A non-increasing time grid is rejected before solving. |

| `test_inference.py` symbol | Fixture and expected behavior |
|---|---|
| `InferenceTests` | `unittest.TestLoader().loadTestsFromTestCase(InferenceTests)` collects optimizer and Pyro contracts. |
| `_linear_regression_data()` | Builds one derivative target `1 + 2*x` with an intercept and one variable feature. |
| `_fit_optimizer()` | Builds a short seeded fit. Supplying `prior_type="LaplacePrior", custom_guide="LaplaceGuide"` exercises the Laplace configuration. |
| `test_families()` | All four standard-VI custom-guide families produce finite losses and correctly shaped draws. |
| `test_warm_guides()` | The supported automatic guides can warm-start fitting on the small design. |
| `test_spike_warm()` | An AutoDelta warm stage and custom spike-and-slab continuation work with and without QR coordinates. |
| `test_alias()` | The `HorseShoePrior` and `HorseShoeGuide` spellings resolve correctly. |
| `test_state_isolation()` | Fitting a second model preserves unrelated Pyro parameters and the first model's same-seed draws. |
| `test_repeat_fit()` | Refitting the same seeded optimizer reproduces the coefficient draws. |
| `test_noise_parameters_distinct()` | Changing the horseshoe global guide parameter leaves the residual-scale location unchanged. |
| `test_debias_separation()` | A threshold-zero fit and least-squares refit recover the toy coefficients while the optimizer stores the posterior mean separately. |
| `test_whitened_cold_start_preserves_prior_and_sigma_floor()` | Maps a nonzero initial guess back to physical coordinates and checks the prior Jacobian and the 0.25 residual floor. |
| `test_target_scaled_qr_preserves_the_physical_model()` | Scaling the QR coordinates by the derivative RMS changes the coordinates while preserving the model in physical units. |
| `test_whitened_custom_guides_match_prior_sites()` | Compares guide and model sample-site names, event sizes, valid supports and finite log probabilities for whitened fits. |
| `test_collapsed_prior_marginals()` | Checks all three supported scale-mixture marginals against independent dense Gaussian evaluations and finite-difference gradients. |
| `test_collapsed_fit_and_sample()` | Each supported collapsed family fits and resamples with the expected shape and floor. A collapsed spike-and-slab request is rejected. |
| `test_invalid_options()` | A mismatched custom guide, negative residual floor or invalid update budget raises `ValueError`. |
| `test_map_warning()` | An automatic-only `AutoDelta` fit emits the point-estimate warning and repeatedly returns the same coefficient values. |

| `test_release.py` symbol | Fixture and expected behavior |
|---|---|
| `ReleaseTests` | `unittest.TestLoader().loadTestsFromTestCase(ReleaseTests)` collects cross-module release regressions. |
| `test_duplicate_and_nearly_collinear_conditional()` | Two duplicate or nearly duplicate columns at residual SD as low as `1e-9` preserve the correct mean and the variance of their sum and difference. |
| `test_wide_design_and_equation_scales()` | An eight-feature, three-row, two-target design compares the conditional mean and covariance with an independent observation-space calculation. |
| `test_arbitrary_constant_and_scale_aware_near_constant()` | Noninteger constant columns and nearly constant columns preserve their scale. Very large and very small varying values exercise the stable scaling path. |
| `test_clone_and_guide_initialization_before_step()` | Cloning preserves a physical initial guess. The guide starts at that guess with and without QR coordinates. |
| `test_clone_and_guide_initialization_before_step.check()` | The local mock evaluates the guide before any optimizer update, inverts its coefficient transform if present, and compares the result with the requested guess. |
| `test_cold_start_without_parent_ols()` | A patched least-squares call fails if invoked. A cold VI start completes without it. |
| `test_projected_likelihood_with_relative_scales()` | Direct and projected Gaussian likelihoods agree on the same coefficients and equation-relative residual scales. |
| `test_weak_form_and_whitening()` | A linear trajectory of slope 2 gives weak targets near twice the design. A known covariance verifies whitening of both outputs. |
| `test_partial_trajectory_retained()` | The scalar blow-up ODE `x'=x^2` keeps finite early samples and records the failure before the final time. |
| `test_partial_trajectory_retained.Square` / `transform()` | The local feature-library stand-in sends `[[2.]]` to `[[4.]]`, generating the quadratic field with a unit coefficient. |
| `test_lv_benchmark_entry()` | Invokes the actual benchmark CLI path with a short budget and verifies all three pinned data controls. |
| `test_effect_cutoff_invariant_to_feature_and_target_units()` | Rescaling one feature and the target preserves the selected support when the corresponding coefficients and target units are converted. |
| `test_wake_transients_known_normal_form()` | Saves analytic training and held-out trajectories in a temporary NPZ, fits the wake model and checks forecast completion and stable-cycle probability. |
| `test_wake_transients_known_normal_form.path()` | Starting amplitudes 0.2 and 1.3 generate training trajectories that approach the unit-radius orbit from below and above. Starting at 0.55 gives the held-out trajectory. |

### `notebooks/LV_example.ipynb` and `.github/workflows/tests.yml`

```mermaid
flowchart TD
    N["LV notebook · exact training derivatives"] --> E["ex_LV.run · standard VI with automatic Student-t configuration"]
    E -->|"Optimizer losses and coefficient draws"| H["Loss trace and coefficient histograms"]
    E -->|"Fitted model and held-out trajectory"| P["sample_posterior and prediction.py"]
    P -->|"100 joint forecast paths"| B["Notebook trajectory bands"]
```

The notebook's cells call `run(seed=987, steps=2000, noise=0., exact_derivatives=True, smoothing_window=0, guide="auto", ...)`. Another cell calls `opt.sample_posterior(100, random_state=42)` and feeds the coefficient matrices to `integrate_coefficient_draws()`. The notebook then compares the trajectory quantiles with the clean held-out path. GitHub Actions runs the automated tests and optimizer doctest when that workflow is triggered.

### Package entry points and launcher

| Script | Data flow and example |
|---|---|
| `sindy_vi/__init__.py` | Re-exports `SBR_VI` from `sbr_vi.py`. For example, `from sindy_vi import SBR_VI` gives the same class used by `fit_experiment()`. |
| `sindy_vi/examples/__init__.py` | Defines the examples package namespace. For example, `from sindy_vi.examples import ex_LV` loads the system module, whose `run()` creates the data and fits the model. |
| `sindy_vi/benchmarks/__init__.py` | Defines the benchmark namespace. For example, `python -m sindy_vi.benchmarks.sweep --defaults` runs the defaults-table entry point. |
| `run_lv.py` | Top-level IDE example supplied with the release. Its keyword arguments feed `ex_LV.run()`. It receives the fitted model, metrics and arrays, then prints the model. |

In this guide, `examples/` and `benchmarks/` refer to subfolders of `sindy_vi/`. The reference covers all 30 Python scripts in the release, including the three test files and the IDE example. Short worked examples for internal methods show their input and output in context. Public entry points are the best place to start when adapting the code to another system.
