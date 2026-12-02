"""Smooth measured states and construct weak-form regression targets."""

import numpy as np
from scipy.signal import savgol_filter


def smooth_training_states(observed, window=0, *, times=None):
    """Apply a cubic Savitzky-Golay filter along the sample axis.

    Parameters
    ----------
    observed : array-like, shape (n_samples,) or (n_samples, n_states)
        Measurements on a uniformly spaced time grid. Columns represent
        state variables and are smoothed independently.
    window : int, default=0
        Window length in samples. Zero returns the observations as an array.
        Positive values must be odd, at least five, and no larger than the
        sample count.

    times : array-like or None, optional
        When smoothing is enabled and times are supplied, require one
        uniformly spaced, increasing timestamp per sample.

    Returns
    -------
    ndarray
        Training states with the same shape as the observations.

    Raises
    ------
    ValueError
        If the observations, window, or supplied time grid fail validation.

    Notes
    -----
    Build the regression library and estimate derivatives from the returned
    states. Apply the filter separately to each training trajectory.
    """
    states = np.asarray(observed)
    if states.ndim not in (1, 2) or states.size == 0:
        raise ValueError("Expected a nonempty state series with time on axis 0")

    n_samples = states.shape[0]
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise ValueError("smoothing_window must be an integer")
    if window == 0:
        return states
    if not 5 <= window <= n_samples or window % 2 != 1:
        raise ValueError(f"smoothing_window must be 0 or an odd integer from 5 to {n_samples}")
    if times is not None:
        dt = np.diff(np.asarray(times, dtype=float))
        if dt.shape != (n_samples - 1,) or dt[0] <= 0 or not np.allclose(dt, dt[0], rtol=1e-8, atol=0):
            raise ValueError("Savitzky-Golay smoothing requires uniformly spaced timestamps")
    return savgol_filter(states, window_length=window, polyorder=3, axis=0)


def weak_regression(states, design, times, width=15, *, residual_covariance=None):
    """Build a weak design and weak derivative targets for one trajectory.

    Integrate the feature columns against phi = (1 - u**2)**2. Use
    integration by parts to transfer the derivative to phi, whose values
    vanish at the window endpoints. Complete windows have disjoint
    interiors and share endpoints. Both integrals are normalized by the
    area of phi. Return arrays with one row per complete window.

    A supplied positive-definite residual_covariance describes the
    normalized weak residual across windows up to a common scale.
    Cholesky whitening applies the same operator to both arrays.
    """
    from scipy.linalg import solve_triangular
    x, theta, t = (np.asarray(a, dtype=float) for a in (states, design, times))
    if (x.ndim != 2 or theta.ndim != 2 or t.ndim != 1 or len(x) != len(t)
            or len(theta) != len(t) or not np.all(np.diff(t) > 0)
            or not all(np.isfinite(a).all() for a in (x, theta, t))):
        raise ValueError("Expected finite aligned state and feature matrices on increasing times")
    if not isinstance(width, (int, np.integer)) or not 5 <= width <= len(t):
        raise ValueError("Weak window length must be between five and the trajectory length")
    rows, targets = [], []
    for start in range(0, len(t) - width + 1, width - 1):
        window = slice(start, start + width)
        tw = t[window]
        half = (tw[-1] - tw[0]) / 2
        u = (tw - tw[0]) / half - 1
        phi = (1 - u**2)**2
        derivative = -4 * u * (1 - u**2) / half
        area = np.trapezoid(phi, tw)
        rows.append(np.trapezoid(phi[:, None] * theta[window], tw, axis=0) / area)
        targets.append(-np.trapezoid(derivative[:, None] * x[window], tw, axis=0) / area)
    rows, targets = np.asarray(rows), np.asarray(targets)
    if residual_covariance is not None:
        cov = np.asarray(residual_covariance, dtype=float)
        if cov.shape != (len(rows), len(rows)) or not np.allclose(cov, cov.T):
            raise ValueError("Expected a symmetric covariance matrix over the weak windows")
        factor = np.linalg.cholesky(cov)
        rows = solve_triangular(factor, rows, lower=True)
        targets = solve_triangular(factor, targets, lower=True)
    return rows, targets
