"""Identify cubic stiffness and damping in an unforced Duffing oscillator.

Fit a cubic library and assess forecasts and energy dissipation on
held-out states.
"""

import argparse
import json

import numpy as np
import pysindy as ps

from varbayes_sindy.examples.example_utils import (fit_experiment, prepare_experiment, resolved_settings,
                                             show_example_plots, simulate_trajectory)
from varbayes_sindy.utils import example_diagnostics


DEFAULT_STEPS = 5000
DEFAULT_PROGRESS_EVERY = 500
COLLAPSED_VI = False
DEFAULT_FAMILY = "StudentT"
DEFAULT_NOISE = 0.00
SMOOTHING_WINDOW = 0  # Zero disables smoothing.
SHOW_DIAGNOSTICS = False
SHOW_COEFFICIENT_DISTRIBUTIONS = False
SHOW_POSTERIOR_TRAJECTORIES = True
SHOW_THRESHOLDED_TRAJECTORY = True
FORECAST_END = None  # None uses the scoring grid endpoint.
# Parameter set 1 from the DSINDy benchmark.
LINEAR_STIFFNESS = 1.
DAMPING = .1
CUBIC_STIFFNESS = 5.
COEFFICIENT_THRESHOLD = .05
SIMULATION_END = 10.
NUM_TIME_POINTS = 601
INITIAL_STATE = (0., 1.)
HELDOUT_STATE = (0.5, 0.)
# Match true coefficients to the feature names used for scoring.
TRUE_COEFFICIENTS = (
    {"x1": 1.},
    {"x0": -LINEAR_STIFFNESS, "x1": -DAMPING, "x0^3": -CUBIC_STIFFNESS},
)


def rhs(t, state):
    """Evaluate the damped Duffing equations for displacement and velocity.

    Parameters
    ----------
    t : float
        Time supplied by the ODE solver. The system is autonomous.
    state : array-like, shape (2,)
        Displacement and velocity.

    Returns
    -------
    ndarray, shape (2,)
        Velocity and acceleration from linear damping and cubic stiffness.
    """
    x, v = state
    acceleration = -LINEAR_STIFFNESS * x - DAMPING * v - CUBIC_STIFFNESS * x**3
    return np.array([v, acceleration])


def run(seed=987, steps=None, noise=DEFAULT_NOISE, exact_derivatives=False, *,
        collapsed_vi=COLLAPSED_VI,
        smoothing_window=SMOOTHING_WINDOW,
        progress_every=DEFAULT_PROGRESS_EVERY,
        show_diagnostics=SHOW_DIAGNOSTICS,
        show_coefficient_distributions=SHOW_COEFFICIENT_DISTRIBUTIONS,
        show_posterior_trajectories=SHOW_POSTERIOR_TRAJECTORIES,
        forecast_end=FORECAST_END,
        show_thresholded_trajectory=SHOW_THRESHOLDED_TRAJECTORY, data_seed=None, inference_seed=None,
        optimizer_options=None, diagnostic_draws=0):
    """Fit a synthetic damped Duffing oscillator with a cubic feature library.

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
    smoothing_window : int, default=0
        Savitzky–Golay window length in samples. Use zero for raw states
        or an odd integer from five to the number of training samples.
        The feature and finite-difference calculations use the same states.
    collapsed_vi : bool, default=False
        Fit latent scales with coefficients marginalized, then sample the
        coefficients conditional on those scales.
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
    The default Student-t prior and guide are used for standard VI. The
    coefficient cutoff is 0.05 in physical units. It applies to the
    reported point estimate.
    """
    if exact_derivatives and smoothing_window != 0:
        raise ValueError("exact_derivatives requires smoothing_window=0")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and nonnegative")
    if exact_derivatives and noise != 0:
        raise ValueError("Use --noise 0 with --exact-derivatives to isolate inference")
    steps = DEFAULT_STEPS if steps is None else steps
    times = np.linspace(0, SIMULATION_END, NUM_TIME_POINTS)
    data_seed = seed if data_seed is None else data_seed
    inference_seed = seed if inference_seed is None else inference_seed
    data = prepare_experiment(rhs, INITIAL_STATE, HELDOUT_STATE, times, noise, data_seed,
                              exact_derivatives, smoothing_window, 6 if noise == 0 else 2)
    observed, heldout, derivatives = data.observed, data.heldout, data.derivatives
    derivative_rms = np.sqrt(np.mean(derivatives ** 2))
    library = ps.PolynomialLibrary(degree=3, include_bias=True)
    options = dict(
        collapsed_vi=collapsed_vi,
        prior_type=DEFAULT_FAMILY + "Prior", custom_guide=DEFAULT_FAMILY + "Guide",
        warm_up=False, num_steps=steps, learning_rate=.02,
        whiten_features=True, scale_qr_by_targets=True,
        sigma_floor=1e-4 * derivative_rms,
        threshold=COEFFICIENT_THRESHOLD, random_state=inference_seed,
        unbias=False,
        custom_guide_kwargs={"init_scale": .001},
        vi_kwargs={"num_samples": 500, "num_particles": 8 if collapsed_vi else 2,
                   "lr_decay": .999 if collapsed_vi else .9985,
                   "progress_every": progress_every},
    )
    model = fit_experiment(data, times, library, options, optimizer_options)

    plot_metrics = show_example_plots(
        model, times, HELDOUT_STATE, heldout, ("Displacement", "Velocity"),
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
                "system": "ddo", "seed": seed, "steps": steps, "noise": noise,
                "exact_derivatives": exact_derivatives,
            },
            rhs=rhs, times=times, heldout=heldout, coefficients_by_term=TRUE_COEFFICIENTS,
            plot_metrics=plot_metrics,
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
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if not np.isfinite(args.noise) or args.noise < 0:
        parser.error("--noise must be finite and nonnegative")
    if args.exact_derivatives and (args.noise != 0 or args.smoothing_window != 0):
        parser.error("--exact-derivatives requires --noise 0 and --smoothing-window 0")
    model, metrics, *_ = run(**vars(args))
    model.print()
    if metrics:
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
