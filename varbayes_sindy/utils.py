"""Evaluate fitted equations and plot uncertainty in coefficients and trajectories."""

import warnings

import numpy as np
from pysindy import STLSQ

from varbayes_sindy.lv_reference import compare_intervals, student_t_posterior_reference
from varbayes_sindy.prediction import integrate_coefficient_draws


def fit_diagnostics(model, observed, derivatives, *, true_coefficients=None,
                    posterior_reference=False):
    """Summarize a fitted Bayesian SINDy model and an independent STLSQ baseline.

    Parameters
    ----------
    model : pysindy.SINDy
        Fitted SINDy model with a VarBayesSindy optimizer.
    observed, derivatives : array-like, shape (n_times, n_states)
        Preprocessed training states and the derivative targets used for the fit.
    true_coefficients : array-like, shape (n_states, n_features), optional
        Known coefficients in fitted feature-library order. When supplied,
        score the baseline's support and its relative coefficient error.
        The relative error is None if all known coefficients are zero.
    posterior_reference : bool, default=False
        Compare VI intervals with an importance-sampling reference. Requires
        a Student-t coefficient prior, a full-rank design with residual
        degrees of freedom, unit relative equation scales, and a positive
        residual-scale floor.

    Returns
    -------
    diagnostics : dict
        JSON-ready point estimates, raw posterior means, marginal coefficient
        and residual-scale intervals, and the STLSQ baseline. Quantiles are
        the 2.5th, 50th, and 97.5th percentiles. Point-mass fits have no
        reported intervals. A reference comparison also reports effective
        sample size.

    Notes
    -----
    The baseline fits the original training design independently using the
    fitted optimizer's threshold. All intervals summarize unthresholded
    draws, and the residual-scale intervals include the likelihood floor.
    """
    optimizer = model.optimizer
    if posterior_reference and optimizer.prior_type.lower().removesuffix("prior") != "studentt":
        raise ValueError("The importance-sampling reference requires the Student-t prior")
    if true_coefficients is not None:
        true_coefficients = np.asarray(true_coefficients)
        if true_coefficients.shape != optimizer.coef_.shape:
            raise ValueError("true_coefficients must match the fitted coefficient shape")

    design = np.asarray(model.feature_library.transform(observed))
    derivatives = np.asarray(derivatives)
    baseline = STLSQ(threshold=optimizer.threshold, alpha=0).fit(design, derivatives)
    baseline_metrics = {"coefficients": baseline.coef_.tolist()}
    if true_coefficients is not None:
        truth_norm = np.linalg.norm(true_coefficients)
        baseline_metrics.update(
            coefficient_relative_error=(
                float(np.linalg.norm(baseline.coef_ - true_coefficients) / truth_norm)
                if truth_norm > 0 else None
            ),
            support_matches_truth=bool(
                np.array_equal(baseline.ind_, np.abs(true_coefficients) > 1e-7)
            ),
        )

    coefficient_intervals = np.moveaxis(
        np.quantile(optimizer.beta_samples, [.025, .5, .975], axis=0), 0, -1
    )
    sigma_interval = np.quantile(optimizer.sigma_samples, [.025, .5, .975])
    has_intervals = not optimizer.posterior_is_point_mass_
    diagnostics = {
        "coefficients": optimizer.coef_.tolist(),
        "refitted_coefficients": (
            optimizer.debiased_coef_.tolist() if optimizer.debiased_coef_ is not None else None
        ),
        "vi_posterior_mean": optimizer.posterior_mean_coef_.tolist(),
        "vi_coefficient_intervals": coefficient_intervals.tolist() if has_intervals else None,
        "vi_derivative_sigma_interval": sigma_interval.tolist() if has_intervals else None,
        "intervals_available": has_intervals,
        "stlsq_baseline": baseline_metrics,
    }
    if posterior_reference and has_intervals:
        if not np.all(optimizer.residual_scales_ == 1.):
            raise ValueError("The independent Student-t reference requires unit residual_scales")
        prior = optimizer.prior_
        reference = student_t_posterior_reference(
            design / optimizer.scale_, derivatives, optimizer.scale_,
            sigma_floor=optimizer.sigma_floor, noise_rate=optimizer.noise_hyper_lambda,
            prior_df=prior.student_t_df, prior_scale=prior.student_t_scale,
        )
        diagnostics["posterior_comparison"] = {
            "reference_effective_sample_size": reference["effective_sample_size"],
            "coefficients": compare_intervals(coefficient_intervals, reference["coefficient_intervals"]),
            "derivative_sigma": compare_intervals(sigma_interval, reference["sigma_interval"]),
        }
    return diagnostics


def example_diagnostics(model, observed, derivatives, *, run_info, rhs, times,
                        heldout, coefficients_by_term, plot_metrics, posterior_reference=False):
    """Build the full diagnostics report for a fitted synthetic example.

    Parameters
    ----------
    model : pysindy.SINDy
        Fitted SINDy model with a VarBayesSindy optimizer.
    observed, derivatives : array-like, shape (n_times, n_states)
        Preprocessed training states and derivative targets used for the fit.
    run_info : dict
        Run settings such as the system name, seed, and number of steps.
    rhs : callable
        Known derivative function with signature ``rhs(t, state)``.
    times : ndarray, shape (n_times,)
        Held-out simulation grid.
    heldout : ndarray, shape (n_times, n_states)
        Reference states, starting at the held-out initial condition.
    coefficients_by_term : sequence of dict
        Known coefficients keyed by feature name, one mapping per equation.
    plot_metrics : dict
        Posterior integration counts returned by the plotting helper, or
        an empty dict when the trajectory plot is disabled.
    posterior_reference : bool, default=False
        Include the Student-t importance-sampling comparison from
        ``fit_diagnostics()`` when applicable.

    Returns
    -------
    diagnostics : dict
        JSON-ready run settings, held-out scores, feature names, selected
        support, prior and guide names, fit summaries, and any plot counts.
    """
    optimizer = model.optimizer
    heldout_metrics, true_coefficients = evaluate_heldout_fit(
        model, rhs, times, heldout[0], heldout, coefficients_by_term, system=run_info["system"],
    )
    return {
        **run_info,
        **heldout_metrics,
        "feature_names": model.get_feature_names(),
        "selected_support": optimizer.support_.tolist(),
        "prior": optimizer.prior_type,
        "guide": getattr(optimizer, "fitted_guide_",
                         optimizer.custom_guide if optimizer.continue_after_warm else optimizer.guide_type),
        **fit_diagnostics(
            model, observed, derivatives, true_coefficients=true_coefficients,
            posterior_reference=posterior_reference,
        ),
        **plot_metrics,
    }


def evaluate_heldout_fit(model, rhs, times, heldout_state, heldout, coefficients_by_term, *, system=None):
    """Score the fitted equations on a separate trajectory.

    Parameters
    ----------
    model : pysindy.SINDy
        Fitted model with coefficient samples and selected support.
    rhs : callable
        Known derivative function with signature ``rhs(t, state)``.
    times : ndarray, shape (n_times,)
        Held-out simulation grid.
    heldout_state : array-like, shape (n_states,)
        Initial condition for the held-out trajectory.
    heldout : ndarray, shape (n_times, n_states)
        Reference states.
    coefficients_by_term : sequence of dict
        Known nonzero coefficients, one mapping from library term name to
        coefficient value per equation.
    system : str or None, optional
        System key for additional physical diagnostics.

    Returns
    -------
    metrics : dict
        Derivative and trajectory RMSE, coefficient error, support scores,
        and the fraction of true active and inactive terms inside their
        marginal intervals for this fit. Trajectory RMSE is None when
        the point forecast fails to complete.
    true_coefficients : ndarray, shape (n_states, n_features)
        Known coefficients in the fitted library column order.

    Raises
    ------
    ValueError
        If the reference equations have the wrong count or require an
        absent library term.
    """
    optimizer = model.optimizer
    exact_derivatives = np.array([rhs(t, state) for t, state in zip(times, heldout)])
    names = model.get_feature_names()
    if len(coefficients_by_term) != optimizer.coef_.shape[0]:
        raise ValueError("Provide one reference coefficient mapping per equation")
    library_terms = set(names)
    for terms in coefficients_by_term:
        missing = terms.keys() - library_terms
        if missing:
            raise ValueError(f"Reference terms missing from the library: {sorted(missing)}")
    true_coefficients = np.array([
        [terms.get(name, 0.) for name in names] for terms in coefficients_by_term
    ])
    true_support = true_coefficients != 0.
    selected = optimizer.support_
    recovered = int(np.sum(true_support & selected))
    lower, upper = np.quantile(optimizer.beta_samples, [.025, .975], axis=0)

    paths, failures = integrate_coefficient_draws(
        optimizer.coef_[None, ...], model.feature_library, heldout_state, times,
        allow_failed=True,
    )
    complete = not failures
    derivative_error = model.predict(heldout) - exact_derivatives
    trajectory_rmse = float(np.sqrt(np.mean((paths[0] - heldout) ** 2))) if complete else None
    metrics = {
        "heldout_derivative_rmse": float(np.sqrt(np.mean(derivative_error ** 2))),
        "coefficient_relative_error": float(
            np.linalg.norm(optimizer.coef_ - true_coefficients) / np.linalg.norm(true_coefficients)
        ),
        "support_precision": recovered / max(1, int(selected.sum())),
        "support_recall": recovered / max(1, int(true_support.sum())),
        "single_fit_truth_in_interval_fraction": {
            label: float(np.mean(((lower <= true_coefficients) & (true_coefficients <= upper))[mask]))
            if mask.any() and not optimizer.posterior_is_point_mass_ else None
            for label, mask in (("active", true_support), ("inactive", ~true_support))
        },
        "heldout_trajectory_success": bool(complete),
        "heldout_trajectory_rmse": trajectory_rmse,
    }
    if system:
        from varbayes_sindy.examples.physics import orbit_metrics
        metrics["physical_diagnostics"] = orbit_metrics(system, model, times, heldout, paths[0] if complete else None)
    return metrics, true_coefficients


def plot_coefficient_distributions(beta_samples, feature_names, equation_names):
    """Plot one marginal distribution per equation and feature.

    Parameters
    ----------
    beta_samples : array-like, shape (n_draws, n_equations, n_features)
        Finite coefficient draws in physical units.
    feature_names : sequence of str
        Feature labels in library column order.
    equation_names : sequence of str
        Labels in coefficient row order.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Histogram grid. Dashed lines mark sample means. Identical draws
        appear as a point mass.

    Raises
    ------
    ValueError
        If the draws are empty, nonfinite, or incompatible with the labels.
    """
    from matplotlib import pyplot as plt

    samples = np.asarray(beta_samples)
    n_equations, n_features = len(equation_names), len(feature_names)
    if (
        samples.ndim != 3 or samples.shape[1:] != (n_equations, n_features)
        or not all(samples.shape) or not np.isfinite(samples).all()
    ):
        raise ValueError("Provide finite coefficient draws matching the equation and feature names")

    fig, axes = plt.subplots(
        n_equations, n_features, squeeze=False, layout="constrained",
        figsize=(2.5 * n_features, 2.7 * n_equations),
    )
    for row, equation in enumerate(equation_names):
        for column, feature in enumerate(feature_names):
            ax = axes[row, column]
            draws = samples[:, row, column]
            is_point_mass = np.all(draws == draws[0])
            if is_point_mass:
                ax.set_yticks([])
                ax.text(.5, .93, "Point mass", ha="center", va="top", transform=ax.transAxes)
            else:
                ax.hist(draws, bins=30, density=True, color="tab:blue", alpha=.65)
            mean = draws[0] if is_point_mass else draws.mean()
            ax.axvline(mean, color="tab:orange", linestyle="--")
            ax.set_title(f"{equation} | {feature}")

    fig.suptitle("Coefficient posteriors (dashed line = posterior mean)")
    fig.supxlabel("Coefficient value (physical units)")
    fig.supylabel("Posterior density")
    return fig


def plot_posterior_trajectories(beta_samples, feature_library, initial_state, times, *,
                                state_names=None, reference=None, progress_every=0,
                                thresholded_coefficients=None):
    """Propagate coefficient draws and plot pointwise trajectory uncertainty.

    Parameters
    ----------
    beta_samples : array-like, shape (n_draws, n_states, n_features)
        Finite, joint coefficient draws in physical units.
    feature_library : object
        Fitted library for constructing the ODE from each draw.
    initial_state : array-like, shape (n_states,)
        Common initial state for all draws.
    times : array-like, shape (n_times,)
        Increasing output time grid.
    state_names : sequence of str or None, optional
        State labels. None uses the labels x0, x1, and so on.
    reference : array-like or None, optional
        Known trajectory in shape (n_times, n_states), overlaid when supplied.
    progress_every : int, default=0
        Report progress every n coefficient draws during forward integration.
        Zero disables reporting.
    thresholded_coefficients : array-like, shape (n_states, n_features), optional
        Thresholded posterior mean coefficients in physical units.
        Integrate them once from the same initial state on the same grid
        and overlay the resulting point forecast. If this solve fails,
        emit a warning and keep the ensemble plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        One panel per state, with the median and central 95% pointwise band.
    quantiles : tuple of ndarray
        Lower bound, median, and upper bound. Each has shape
        (n_times, n_states).
    failures : list of dict
        Draw index, reason, and the grid times bracketing each failure when available.

    Raises
    ------
    ValueError
        If draw, state, reference, or time dimensions are incompatible,
        or the supplied thresholded coefficients are invalid.

    Notes
    -----
    Bands reflect coefficient uncertainty at a fixed initial condition.
    If some draws fail, the title reports how many completed and the band
    uses all draws available at each time. The percentiles apply separately at each time.
    """
    from matplotlib import pyplot as plt

    samples = np.asarray(beta_samples)
    initial_state = np.asarray(initial_state, dtype=float)
    times = np.asarray(times, dtype=float)
    if samples.ndim != 3 or not all(samples.shape) or not np.isfinite(samples).all():
        raise ValueError("Provide finite coefficient draws shaped (draws, states, features)")
    if initial_state.shape != (samples.shape[1],) or not np.isfinite(initial_state).all():
        raise ValueError("Initial state must have one finite value per equation")
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("Provide a finite one-dimensional time grid")
    if state_names is None:
        state_names = [f"x{i}" for i in range(initial_state.size)]
    if len(state_names) != initial_state.size:
        raise ValueError("Provide one name per state")
    if reference is not None:
        reference = np.asarray(reference)
        if reference.shape != (times.size, initial_state.size):
            raise ValueError("Reference must be shaped (times, states)")

    if thresholded_coefficients is not None:
        thresholded_coefficients = np.asarray(thresholded_coefficients, dtype=float)
        if (thresholded_coefficients.shape != samples.shape[1:]
                or not np.isfinite(thresholded_coefficients).all()):
            raise ValueError("Provide finite thresholded coefficients shaped (states, features)")

    paths, failures = integrate_coefficient_draws(
        samples, feature_library, initial_state, times, allow_failed=True,
        progress_every=progress_every,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        lower, median, upper = np.nanquantile(paths, [.025, .5, .975], axis=0)
    thresholded_path = None
    if thresholded_coefficients is not None:
        thresholded_paths, thresholded_failures = integrate_coefficient_draws(
            thresholded_coefficients[None, ...], feature_library, initial_state, times, allow_failed=True,
        )
        if thresholded_failures:
            reason = thresholded_failures[0]["reason"]
            warnings.warn(f"Thresholded-coefficient trajectory failed: {reason}",
                          RuntimeWarning, stacklevel=2)
        else:
            thresholded_path = thresholded_paths[0]

    fig, axes = plt.subplots(
        initial_state.size, 1, sharex=True, squeeze=False, layout="constrained",
        figsize=(9, 2.6 * initial_state.size + .6),
    )
    band_label = "95% pointwise band"
    title = f"Posterior trajectories ({len(samples) - len(failures)}/{len(samples)} integrations completed)"
    if failures:
        band_label += " among draws reaching each time"
    for i, ax in enumerate(axes[:, 0]):
        ax.fill_between(times, lower[:, i], upper[:, i], alpha=.25, label=band_label)
        ax.plot(times, median[:, i], color="tab:blue", label="Posterior median")
        if thresholded_path is not None:
            ax.plot(times, thresholded_path[:, i], color="tab:orange", label="Thresholded coefficients")
        if reference is not None:
            ax.plot(times, reference[:, i], color=".25", linestyle="--", label="Reference trajectory")
        ax.set_ylabel(state_names[i])
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Time")
    fig.suptitle(title)
    return fig, (lower, median, upper), failures
