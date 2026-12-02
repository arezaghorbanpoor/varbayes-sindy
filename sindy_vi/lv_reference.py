"""Importance-sampling reference for a fixed-design Student-t regression.

Use the Lotka–Volterra module with the Student-t prior, a positive residual
floor, and posterior diagnostics enabled to compare approximate intervals
with the weighted reference intervals.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import t as student_t


def _weighted_quantiles(draws, weights):
    """Calculate weighted marginal quantiles along the draw axis."""
    columns = draws.reshape(len(draws), -1).T
    intervals = []
    for column in columns:
        order = np.argsort(column)
        intervals.append(np.interp(
            [.025, .5, .975], np.cumsum(weights[order]), column[order]
        ))
    return np.asarray(intervals).reshape(*draws.shape[1:], 3)


def student_t_posterior_reference(
    design, derivatives, feature_scale, *, sigma_floor, noise_rate,
    prior_df, prior_scale, draws=200_000, seed=2718
):
    """Estimate marginal posterior intervals with importance sampling.

    Parameters
    ----------
    design : ndarray, shape (n_samples, n_features)
        Full-rank library evaluated in the scaled feature basis.
    derivatives : ndarray, shape (n_samples, n_targets)
        Training derivatives in physical units.
    feature_scale : ndarray, shape (n_features,)
        Library column scales used to convert coefficients back to physical
        units.
    sigma_floor : float
        Positive offset for the derivative residual standard deviation.
    noise_rate : float
        Rate of the unit-shape Gamma prior on the excess residual scale.
    prior_df, prior_scale : float
        Degrees of freedom and scale for the Student-t coefficient prior.
    draws : int, default=200000
        Number of proposal draws.
    seed : int, default=2718
        Seed for the proposal sampler.

    Returns
    -------
    reference : dict
        Coefficient and effective residual-scale intervals in physical
        units, ordered as the 2.5th, 50th, and 97.5th percentiles. Also
        contains the importance-weight effective sample size.

    Raises
    ------
    ValueError
        If the design is rank-deficient, residual degrees of freedom are
        unavailable, or the floor is not positive.
    RuntimeError
        If the scale grid misses proposal tails or the effective sample
        size falls below 1000.
    """
    q, r = np.linalg.qr(design, mode="reduced")
    if np.linalg.matrix_rank(r) != design.shape[1]:
        raise ValueError("The Student-t reference requires a full-rank feature library")
    beta = np.linalg.solve(r, q.T @ derivatives)
    residual = derivatives - design @ beta
    sse = np.sum(residual ** 2)
    dof = derivatives.size - beta.size
    if dof <= 0 or sigma_floor <= 0:
        raise ValueError("The Student-t reference requires residual degrees of freedom and a positive floor")

    # Integrate the flat-coefficient-prior proposal in log-excess coordinates.
    # Include the log Jacobian and the exponential density of the excess SD.
    center = np.log(max(sigma_floor, np.sqrt(sse / dof)))
    log_excess = np.linspace(center - 40, center + 10, 40_001)
    excess = np.exp(log_excess)
    sigma = sigma_floor + excess
    log_density = log_excess - noise_rate * excess - dof * np.log(sigma) - sse / (2 * sigma ** 2)
    density = np.exp(log_density - log_density.max())
    if max(density[0], density[-1]) > 1e-8:
        raise RuntimeError("The Student-t reference scale grid does not cover the proposal tails")
    cdf = cumulative_trapezoid(density, log_excess, initial=0.)
    cdf /= cdf[-1]

    # Draw from the Gaussian coefficient proposal conditional on sigma.
    # Importance weights restore the Student-t coefficient density.
    rng = np.random.default_rng(seed)
    sigma = sigma_floor + np.exp(np.interp(rng.random(draws), cdf, log_excess))
    noise = rng.standard_normal((draws, derivatives.shape[1], design.shape[1]))
    inverse_r = np.linalg.solve(r, np.eye(r.shape[0]))
    coefficients = beta.T + sigma[:, None, None] * (noise @ inverse_r.T)
    log_weights = student_t.logpdf(coefficients, df=prior_df, scale=prior_scale).sum(axis=(1, 2))
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    ess = 1 / np.sum(weights ** 2)
    if ess < 1000:
        raise RuntimeError(f"Student-t reference has only {ess:.0f} effective draws (minimum 1000)")
    return {
        "coefficient_intervals": _weighted_quantiles(coefficients / feature_scale, weights),
        "sigma_interval": _weighted_quantiles(sigma, weights),
        "effective_sample_size": float(ess),
    }


def compare_intervals(vi, reference):
    """Compare VI and reference intervals element by element.

    Parameters
    ----------
    vi, reference : ndarray, shape (..., 3)
        Intervals ordered as lower bound, median, and upper bound.

    Returns
    -------
    comparison : dict
        JSON-ready reference intervals, VI minus reference differences,
        agreement flags, and VI intervals. Agreement requires the
        VI median to lie within half a reference width of the reference
        median and the VI width to lie between half and twice the
        reference width.
    """
    reference_width = reference[..., 2] - reference[..., 0]
    vi_width = vi[..., 2] - vi[..., 0]
    median_difference = vi[..., 1] - reference[..., 1]
    agreement = (
        (np.abs(median_difference) <= 0.5 * reference_width)
        & (vi_width >= 0.5 * reference_width)
        & (vi_width <= 2 * reference_width)
    )
    return {
        "reference": reference.tolist(),
        "vi_minus_reference": (vi - reference).tolist(),
        "agreement": agreement.tolist(),
        "vi": vi.tolist(),
    }
