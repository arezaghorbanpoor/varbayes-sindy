"""Recover Lotka–Volterra equations from a synthetic predator–prey trajectory.

Fit a quadratic candidate library on one initial condition, then check the
learned dynamics on a separate clean trajectory.
"""

import argparse
import json

import numpy as np
import pysindy as ps

from varbayes_sindy.examples.example_utils import (fit_experiment, prepare_experiment, resolved_settings,
                                             show_example_plots, simulate_trajectory)
from varbayes_sindy.utils import example_diagnostics


DEFAULT_STEPS = 2000
DEFAULT_PROGRESS_EVERY = 500
COLLAPSED_VI = False
DEFAULT_FAMILY = "Horseshoe"
DEFAULT_NOISE = .05
SMOOTHING_WINDOW = 11  # Zero disables smoothing.
SHOW_DIAGNOSTICS = False
SHOW_COEFFICIENT_DISTRIBUTIONS = False
SHOW_POSTERIOR_TRAJECTORIES = True
SHOW_THRESHOLDED_TRAJECTORY = False
FORECAST_END = 45
SIMULATION_END = 30.
NUM_TIME_POINTS = 601
INITIAL_STATE = (10., 5.)
HELDOUT_STATE = (7., 3.)
TRUE_COEFFICIENTS = (
    {"x0": 1., "x0 x1": -.3},
    {"x1": -1., "x0 x1": .2},
)
GUIDE_FAMILIES = {
    "student-t": "StudentT",
    "laplace": "Laplace",
    "horseshoe": "Horseshoe",
    "spike-slab": "SpikeSlab",
}


def rhs(t, state):
    """Return the simulator's time derivatives for the prey and predator states."""
    prey, predator = state
    return np.array([prey - .3 * prey * predator, .2 * prey * predator - predator])


def run(seed=987, steps=None, noise=DEFAULT_NOISE, exact_derivatives=False, *,
        posterior_reference=False, coefficient_start=0., guide="auto",
        smoothing_window=SMOOTHING_WINDOW, collapsed_vi=COLLAPSED_VI,
        progress_every=DEFAULT_PROGRESS_EVERY,
        show_diagnostics=SHOW_DIAGNOSTICS,
        show_coefficient_distributions=SHOW_COEFFICIENT_DISTRIBUTIONS,
        show_posterior_trajectories=SHOW_POSTERIOR_TRAJECTORIES,
        forecast_end=FORECAST_END,
        show_thresholded_trajectory=SHOW_THRESHOLDED_TRAJECTORY, data_seed=None, inference_seed=None,
        optimizer_options=None, diagnostic_draws=0):
    """Fit a synthetic predator–prey system and evaluate a separate trajectory.

    Parameters
    ----------
    seed : int, default=987
        Fallback for the data and inference seeds.
    steps : int or None, optional
        Optimization budget. None uses DEFAULT_STEPS.
    noise : float, optional
        Standard deviation of additive Gaussian state measurement noise.
        The default is DEFAULT_NOISE for this system.
    exact_derivatives : bool, default=False
        Evaluate the true right-hand side on clean states. Requires both
        noise and smoothing_window to be zero.
    smoothing_window : int, default=11
        Savitzky–Golay window length in samples. Use zero for raw states
        or an odd integer from five to the number of training samples.
        The feature and finite-difference calculations use the same states.
    collapsed_vi : bool, default=False
        Fit latent scales with coefficients marginalized, then sample the
        coefficients conditional on those scales.
    posterior_reference : bool, default=False
        Compare marginal intervals with the independent importance-sampling
        calculation. Requires diagnostics, a Student-t prior, and the
        reference routine's regression conditions.
    coefficient_start : float, default=0.0
        Common initial coefficient location in physical units for standard VI.
    guide : str, default="auto"
        With standard VI, "auto" pairs a Student-t prior with a multivariate
        normal guide. Named families use their matching custom guides.
        With collapsed VI, this option selects the prior and "auto" means
        Student-t. The CLI defaults to horseshoe.
    data_seed, inference_seed : int or None, optional
        Seeds for synthetic measurements and inference, respectively.
        Each falls back to seed when omitted.
    optimizer_options : dict or None, optional
        Override VarBayesSindy settings. Nested vi_kwargs overrides merge by key.
    show_diagnostics : bool, default=False
        Return fit settings, held-out scores, posterior summaries, and the
        sequentially thresholded least-squares (STLSQ) baseline.
    show_coefficient_distributions, show_posterior_trajectories : bool
        Plot marginal coefficient histograms or pointwise trajectory bands.
    show_thresholded_trajectory : bool
        Overlay the trajectory from the thresholded coefficient mean when
        the posterior trajectory plot is enabled.
    forecast_end : float or None, optional
        End time for posterior propagation and its reference trajectory.
        None reuses the scoring grid endpoint. Held-out fit scores still
        use the original scoring grid.
    diagnostic_draws : int, default=0
        Positive values cap the reproducible trajectory subset and enable
        trajectory diagnostics without a plot. With zero and plotting
        enabled, integrate the full posterior ensemble.
    progress_every : int, optional
        Report every n training steps and plotted trajectory integrations.
        Zero disables progress updates.

    Returns
    -------
    model : pysindy.SINDy
        Fitted model with a sparse point estimate and joint posterior draws.
    metrics : dict
        Requested diagnostics, or an empty dictionary when disabled.
    times : ndarray, shape (n_times,)
        Original training and held-out scoring grid.
    observed, heldout : ndarray, shape (n_times, n_states)
        Raw training observations and the clean held-out trajectory.

    Notes
    -----
    The quadratic library includes the bilinear prey–predator interaction.
    The default forecast extends to time 45, while held-out scores use
    the original grid ending at time 30.
    """
    if not np.isfinite(coefficient_start):
        raise ValueError("coefficient_start must be finite")
    if exact_derivatives and smoothing_window != 0:
        raise ValueError("exact_derivatives requires smoothing_window=0")
    if exact_derivatives and noise != 0:
        raise ValueError("Use --noise 0 with --exact-derivatives to isolate inference")
    if guide != "auto" and guide not in GUIDE_FAMILIES:
        raise ValueError(f"Choose auto or one of {tuple(GUIDE_FAMILIES)}")
    if collapsed_vi and guide == "spike-slab":
        raise ValueError("Collapsed VI requires the auto, student-t, horseshoe, or laplace option")
    if posterior_reference and not show_diagnostics:
        raise ValueError("posterior_reference requires show_diagnostics=True")
    if posterior_reference and guide not in {"auto", "student-t"}:
        raise ValueError("The importance-sampling reference requires the Student-t prior")
    steps = DEFAULT_STEPS if steps is None else steps
    times = np.linspace(0, SIMULATION_END, NUM_TIME_POINTS)
    data_seed = seed if data_seed is None else data_seed
    inference_seed = seed if inference_seed is None else inference_seed
    data = prepare_experiment(rhs, INITIAL_STATE, HELDOUT_STATE, times, noise, data_seed,
                              exact_derivatives, smoothing_window, 2)
    observed, heldout, derivatives = data.observed, data.heldout, data.derivatives
    library = ps.PolynomialLibrary(degree=2, include_bias=True)
    initial_guess = (None if coefficient_start == 0 else np.full(
        (observed.shape[1], library.fit(data.training).n_output_features_), coefficient_start))
    if collapsed_vi:
        family = GUIDE_FAMILIES.get(guide, "StudentT")
        inference = dict(prior_type=family + "Prior", num_steps=steps, learning_rate=.02)
    elif guide == "auto":
        inference = dict(
            prior_type="StudentTPrior", guide_type="AutoMultivariateNormal",
            warm_up=True, continue_after_warm=False, warm_steps=steps,
            learning_rate_warm=.02, guide_kwargs={"init_scale": .02},
        )
    else:
        family = GUIDE_FAMILIES[guide]
        inference = dict(
            prior_type=family + "Prior", custom_guide=family + "Guide",
            warm_up=False, num_steps=steps, learning_rate=.02,
        )
    options = dict(
        collapsed_vi=collapsed_vi,
        whiten_features=True, sigma_floor=.005, threshold=.1,
        random_state=inference_seed, unbias=False, initial_guess=initial_guess,
        vi_kwargs={"num_samples": 1000, "num_particles": 8 if collapsed_vi else 2,
                   "lr_decay": .999 if collapsed_vi else .9985,
                   "progress_every": progress_every},
        **inference,
    )
    model = fit_experiment(data, times, library, options, optimizer_options)

    plot_metrics = show_example_plots(
        model, times, HELDOUT_STATE, heldout, ("Prey", "Predator"),
        show_coefficient_distributions=show_coefficient_distributions,
        show_posterior_trajectories=show_posterior_trajectories,
        progress_every=progress_every, forecast_end=forecast_end, rhs=rhs,
        show_thresholded_trajectory=show_thresholded_trajectory, diagnostic_draws=diagnostic_draws,
    )
    metrics = {}
    if show_diagnostics:
        metrics = example_diagnostics(
            model, data.training, derivatives,
            run_info={
                "optimizer_settings": resolved_settings(model.optimizer),
                "data_seed": data_seed, "inference_seed": inference_seed, "smoothing_window": smoothing_window,
                "smoothing_span": (max(0, smoothing_window - 1) * float(times[1] - times[0])),
                "difference_order": None if exact_derivatives else data.differentiate.order,
                "scoring_end": float(times[-1]), "forecast_end": forecast_end or float(times[-1]),
                "system": "lv", "seed": seed, "steps": steps, "noise": noise,
                "exact_derivatives": exact_derivatives,
                "coefficient_start": float(coefficient_start),
            },
            rhs=rhs, times=times, heldout=heldout, coefficients_by_term=TRUE_COEFFICIENTS,
            plot_metrics=plot_metrics,
            posterior_reference=posterior_reference,
        )
    return model, metrics, times, observed, heldout


def main():
    """Print fitted equations and the optional JSON diagnostics report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-seed", type=int,
                        help="measurement noise seed (defaults to --seed)")
    parser.add_argument("--inference-seed", type=int,
                        help="variational fit seed (defaults to --seed)")
    parser.add_argument("--diagnostic-draws", type=int, default=0, help="cap the forecast subset (0 uses all draws for plots). Combine with --show-diagnostics to report forecasts without figures")
    parser.add_argument("--seed", type=int, default=987,
                        help="fallback for the measurement noise and inference seeds (default: %(default)s)")
    parser.add_argument("--steps", type=int, help=f"optimization steps (default: {DEFAULT_STEPS})")
    parser.add_argument("--collapsed-vi", action=argparse.BooleanOptionalAction, default=COLLAPSED_VI,
                        help="fit the scale distributions with the coefficients integrated out")
    parser.add_argument("--progress-every", type=int, default=DEFAULT_PROGRESS_EVERY, metavar="N",
                        help="report every N SVI steps and posterior trajectory draws (0 disables)")
    parser.add_argument("--forecast-end", type=float, default=FORECAST_END,
                        help="posterior forecast end time (default: %(default)s, None uses the scoring endpoint)")
    parser.add_argument("--noise", type=float, default=DEFAULT_NOISE,
                        help="Gaussian state measurement noise SD (default: %(default)s)")
    parser.add_argument("--smoothing-window", type=int, default=SMOOTHING_WINDOW, metavar="N",
                        help="Savitzky-Golay window in samples (0 disables smoothing, default: %(default)s)")
    parser.add_argument("--exact-derivatives", action="store_true",
                        help="use the simulator's rates (requires --noise 0 and --smoothing-window 0)")
    parser.add_argument("--guide", choices=("auto", *GUIDE_FAMILIES), default=DEFAULT_FAMILY.lower(),
                        help="match the prior and guide in standard VI or select the prior in collapsed VI (default: %(default)s)")
    parser.add_argument("--posterior-reference", action="store_true",
                        help="compare intervals against the Student-t reference (requires --guide auto or student-t and --show-diagnostics)")
    parser.add_argument("--coefficient-start", type=float, default=0.,
                        help="initial mean for every coefficient in physical units (default: 0)")
    parser.add_argument("--show-diagnostics", action=argparse.BooleanOptionalAction,
                        default=SHOW_DIAGNOSTICS,
                        help="print the full JSON diagnostics report (default: %(default)s)")
    parser.add_argument("--show-coefficient-distributions", action=argparse.BooleanOptionalAction,
                        default=SHOW_COEFFICIENT_DISTRIBUTIONS,
                        help="show marginal coefficient distributions after fitting")
    parser.add_argument("--show-posterior-trajectories", action=argparse.BooleanOptionalAction,
                        default=SHOW_POSTERIOR_TRAJECTORIES,
                        help="plot pointwise 95%% bands from joint posterior coefficient draws")
    parser.add_argument("--show-thresholded-trajectory", action=argparse.BooleanOptionalAction,
                        default=SHOW_THRESHOLDED_TRAJECTORY,
                        help="overlay the thresholded-coefficient trajectory on the posterior plot")
    args = parser.parse_args()
    if args.diagnostic_draws < 0:
        parser.error("--diagnostic-draws must be nonnegative")
    if args.exact_derivatives and (args.noise != 0 or args.smoothing_window != 0):
        parser.error("--exact-derivatives requires --noise 0 and --smoothing-window 0")
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if args.collapsed_vi and args.guide == "spike-slab":
        parser.error("--collapsed-vi supports --guide auto, student-t, horseshoe, or laplace")
    if args.posterior_reference and not args.show_diagnostics:
        parser.error("--posterior-reference requires --show-diagnostics")
    if args.posterior_reference and args.guide not in {"auto", "student-t"}:
        parser.error("--posterior-reference requires --guide auto or student-t")
    model, metrics, *_ = run(**vars(args))
    model.print()
    if metrics:
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
