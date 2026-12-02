"""Shared simulation, data preparation, fitting, and forecast diagnostics."""

from dataclasses import dataclass
from inspect import signature
from time import perf_counter

import numpy as np
import pysindy as ps
from varbayes_sindy import VarBayesSindy
from varbayes_sindy.preprocessing import smooth_training_states
from varbayes_sindy.prediction import integrate_coefficient_draws, forecast_summary
from scipy.integrate import solve_ivp

from varbayes_sindy.utils import plot_coefficient_distributions, plot_posterior_trajectories


def simulate_trajectory(rhs, initial_state, times):
    """Integrate a reference ODE on a requested time grid.

    Parameters
    ----------
    rhs : callable
        Derivative function with signature ``rhs(t, state)``.
    initial_state : array-like, shape (n_states,)
        State at the first time point.
    times : array-like, shape (n_times,)
        Increasing output times spanning the integration interval.

    Returns
    -------
    states : ndarray, shape (n_times, n_states)
        Reference states on the requested time grid.

    Raises
    ------
    RuntimeError
        If the ODE solver reports a failure.
    """
    solution = solve_ivp(
        rhs, (times[0], times[-1]), initial_state,
        t_eval=times, rtol=1e-10, atol=1e-12,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T


def show_example_plots(model, times, initial_state, reference, state_names, *,
                       show_coefficient_distributions, show_posterior_trajectories,
                       progress_every=0, forecast_end=None, rhs=None,
                       show_thresholded_trajectory=False, diagnostic_draws=0, draw_seed=0):
    """Display enabled figures and return trajectory integration diagnostics.

    Parameters
    ----------
    model : pysindy.SINDy
        Fitted model with joint posterior draws in physical units.
    times : ndarray, shape (n_times,)
        Forward integration grid.
    initial_state : array-like, shape (n_states,)
        Shared initial state for the posterior trajectories.
    reference : ndarray, shape (n_times, n_states)
        Reference states on the same grid.
    state_names : sequence of str
        State labels in the fitted equation order.
    show_coefficient_distributions, show_posterior_trajectories : bool
        Enable the corresponding figures independently.
    progress_every : int, default=0
        Report progress every n posterior trajectory draws when enabled.
    forecast_end : float or None, optional
        End time for posterior propagation. A new end time preserves
        the start and sample count of the supplied grid. None reuses
        the original grid.
    rhs : callable, optional
        Known derivative function for the reference overlay. Required
        when posterior propagation uses a different end time.
    show_thresholded_trajectory : bool, default=False
        Overlay the forecast from the thresholded posterior mean
        coefficients when the trajectory plot is enabled.
    diagnostic_draws : int, default=0
        Positive values cap the ensemble and calculate forecast diagnostics
        even when the trajectory figure is disabled.
    draw_seed : int, default=0
        Seed for drawing the forecast subset without replacement.

    Returns
    -------
    diagnostics : dict
        Forecast timing, failure information, and per-time draw counts.
        A run without figures also returns pointwise quantiles.
    """
    diagnostics = {}
    if diagnostic_draws < 0:
        raise ValueError("diagnostic_draws must be nonnegative")
    samples = model.optimizer.beta_samples
    if model.optimizer.posterior_is_point_mass_:
        show_posterior_trajectories = False
        diagnostic_draws = 0
    if show_posterior_trajectories or diagnostic_draws:
        if forecast_end is not None and forecast_end != times[-1]:
            if not np.isfinite(forecast_end) or forecast_end <= times[0] or rhs is None:
                raise ValueError("A changed forecast end requires a positive horizon and a reference RHS")
            times = np.linspace(times[0], forecast_end, len(times))
            reference = simulate_trajectory(rhs, initial_state, times)
        if diagnostic_draws:
            rng = np.random.default_rng(draw_seed)
            indices = np.sort(rng.choice(len(samples), min(diagnostic_draws, len(samples)), replace=False))
            samples = samples[indices]
        started = perf_counter()
        if show_posterior_trajectories:
            _, _, failures = plot_posterior_trajectories(
                samples, model.feature_library, initial_state, times,
                state_names=state_names, reference=reference, progress_every=progress_every,
                thresholded_coefficients=model.optimizer.sparse_coef_ if show_thresholded_trajectory else None,
            )
            diagnostics["posterior_trajectories"] = {
                "time": times.tolist(),
                "available_draws": [len(samples) - sum(f["last_valid_time"] is None or f["last_valid_time"] < t
                                                        for f in failures) for t in times],
                "draws": len(samples), "failed_integrations": len(failures),
                "failure_probability": len(failures) / len(samples), "failures": failures,
            }
        else:
            paths, failures = integrate_coefficient_draws(samples, model.feature_library, initial_state,
                                                         times, allow_failed=True)
            diagnostics["posterior_trajectories"] = forecast_summary(paths, failures, times)
        diagnostics["posterior_trajectories"].update(forecast_end=float(times[-1]),
                                                    seconds=perf_counter() - started, subset_seed=draw_seed)
    if show_coefficient_distributions:
        plot_coefficient_distributions(model.optimizer.beta_samples, model.get_feature_names(),
                                      [f"d({name})/dt" for name in state_names])
    if show_posterior_trajectories or show_coefficient_distributions:
        from matplotlib import pyplot as plt
        plt.show()
    return diagnostics


@dataclass(frozen=True)
class ExperimentData:
    """Store raw and preprocessed training states, targets, and held-out truth."""
    observed: np.ndarray
    training: np.ndarray
    heldout: np.ndarray
    derivatives: np.ndarray
    differentiate: ps.FiniteDifference


def prepare_experiment(rhs, initial, test_initial, times, noise, data_seed, exact, window, order):
    """Simulate independent initial conditions and construct matched training arrays.

    Generate noise on the training states only. The feature library and the
    finite-difference estimator both use the same preprocessed states. The
    exact-rate control evaluates the true right-hand side on clean states.
    """
    if noise < 0 or not np.isfinite(noise):
        raise ValueError("noise must be finite and nonnegative")
    if exact and (noise or window):
        raise ValueError("exact derivatives require zero noise and zero smoothing")
    clean = simulate_trajectory(rhs, initial, times)
    heldout = simulate_trajectory(rhs, test_initial, times)
    observed = clean + np.random.default_rng(data_seed).normal(0, noise, clean.shape)
    training = smooth_training_states(observed, window, times=times)
    differentiate = ps.FiniteDifference(order=order)
    rates = np.array([rhs(t, x) for t, x in zip(times, clean)]) if exact else differentiate(training, times)
    return ExperimentData(observed, training, heldout, rates, differentiate)


def fit_experiment(data, times, library, options, overrides):
    """Fit PySINDy with supplied derivatives and optional optimizer overrides.

    Merge vi_kwargs overrides by key so callers can change a single inference
    setting. Other override keys replace their corresponding option.
    """
    options = dict(options)
    for key, value in (overrides or {}).items():
        if key == "vi_kwargs":
            value = {**options[key], **value}
        options[key] = value
    model = ps.SINDy(optimizer=VarBayesSindy(**options), feature_library=library,
                     differentiation_method=data.differentiate)
    return model.fit(data.training, t=times, x_dot=data.derivatives)


def resolved_settings(optimizer):
    """Report effective model, optimizer, sampling, and timing settings."""
    prior = optimizer.prior_
    prior_options = {name: float(getattr(prior, name)) for name, item in signature(type(prior)).parameters.items()
                     if item.default is not item.empty and hasattr(prior, name)}
    params = optimizer.get_params(deep=False)
    keep = ("noise_hyper_lambda", "sigma_floor", "threshold", "unbias", "normalize_data", "whiten_features",
            "scale_qr_by_targets", "learning_rate", "learning_rate_warm", "warm_steps", "num_steps",
            "warm_up", "continue_after_warm", "random_state", "collapsed_vi", "projected_likelihood")
    return {**{key: params[key] for key in keep}, "prior": type(prior).__name__, "prior_kwargs": prior_options,
            "fitted_guide": optimizer.fitted_guide_, "guide_kwargs": optimizer.guide_kwargs or {},
            "custom_guide_init_scale": ((optimizer.custom_guide_kwargs or {}).get("init_scale", .02)
                                        if optimizer.continue_after_warm and not optimizer.collapsed_vi else None),
            "collapsed_log_scale_initial_sd": ({"residual": .02, "other": .5} if optimizer.collapsed_vi else None),
            "num_particles": (optimizer.vi_kwargs or {}).get("num_particles", 1),
            "lr_decay": (optimizer.vi_kwargs or {}).get("lr_decay", 1.),
            "num_samples": len(optimizer.beta_samples),
            "precision": "float64" if optimizer.collapsed_vi else optimizer.precision,
            "residual_scales": optimizer.residual_scales_.tolist(),
            "design_rank": optimizer.design_rank_, "design_condition": optimizer.design_condition_,
            "training_seconds": optimizer.training_seconds_, "sampling_seconds": optimizer.sampling_seconds_}
