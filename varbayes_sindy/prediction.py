"""Propagate joint coefficient draws through the learned dynamical system.

Each integration keeps one complete coefficient draw fixed. Optional state
measurement noise is added at the requested output times after integration.
"""
import warnings

import numpy as np
from scipy.integrate import solve_ivp

def _feature_evaluator(feature_library):
    """Build a single-state feature evaluator for the solver."""
    try:
        from pysindy.feature_library import FourierLibrary, PolynomialLibrary
        from pysindy.feature_library.base import ConcatLibrary
    except ImportError:
        FourierLibrary = PolynomialLibrary = ConcatLibrary = None

    # Reuse polynomial powers or Fourier frequencies at every solver step.
    if type(feature_library) is PolynomialLibrary:
        powers = feature_library.powers_
        return lambda state: np.prod(state ** powers, axis=1)
    if type(feature_library) is FourierLibrary:
        frequencies = np.arange(1, feature_library.n_frequencies + 1)[:, None]
        functions = []
        if feature_library.include_sin:
            functions.append(np.sin)
        if feature_library.include_cos:
            functions.append(np.cos)

        def evaluate_fourier(state):
            angles = frequencies * state
            return np.stack([function(angles) for function in functions], axis=-1).ravel()

        return evaluate_fourier
    if type(feature_library) is ConcatLibrary:
        evaluators = [_feature_evaluator(library) for library in feature_library.libraries]
        return lambda state: np.concatenate([evaluate(state) for evaluate in evaluators])
    return lambda state: np.asarray(feature_library.transform(state.reshape(1, -1))).ravel()


def integrate_coefficient_draws(beta_samples, feature_library, y0, t, observation_sigma=None,
                                random_state=0, allow_failed=False, *, progress_every=0):
    """Integrate one dynamical system for each joint coefficient draw.

    Parameters
    ----------
    beta_samples : array-like, shape (n_draws, n_states, n_features)
        Coefficients in the original library basis. Each matrix is kept fixed
        throughout its integration.
    feature_library : object
        Fitted library with a ``transform`` method that accepts a batch of
        state rows.
    y0 : array-like, shape (n_states,)
        Initial state shared by the draws.
    t : array-like, shape (n_times,)
        Strictly increasing time grid with at least two points.
    observation_sigma : float or array-like, optional
        State measurement standard deviation, scalar or one per state.
        When supplied, independent Gaussian noise is added at each sampled
        time after integration.
    random_state : int or None, default=0
        Seed for optional state measurement noise.
    allow_failed : bool, default=False
        Return failure diagnostics and keep each available trajectory prefix.
        The remainder of an incomplete path is NaN.
    progress_every : int, default=0
        Print the number of draws processed and failed after every n draws
        and at the end. Zero disables reporting.

    Returns
    -------
    paths : ndarray, shape (n_draws, n_times, n_states)
        Integrated trajectories in input draw order.
    failures : list of dict
        Zero-based draw indices, failure reasons, and the last valid and first
        missing requested output times, when available.

    Raises
    ------
    ValueError
        If times, coefficient dimensions, state noise, or the reporting
        interval are invalid.
    RuntimeError
        If any solve fails and ``allow_failed`` is False.

    Notes
    -----
    The optimizer's residual scale describes derivative noise. Specify
    ``observation_sigma`` separately for state measurement noise. If the input
    draws use a chosen support, label the resulting ensemble accordingly.
    """
    if isinstance(progress_every, bool) or not isinstance(progress_every, int) or progress_every < 0:
        raise ValueError("progress_every must be a nonnegative integer")
    beta_samples=np.asarray(beta_samples)
    t=np.asarray(t,dtype=float)
    y0=np.asarray(y0,dtype=float)
    if t.ndim!=1 or len(t)<2 or not np.all(np.diff(t)>0):
        raise ValueError("t must be strictly increasing with at least two points")
    if beta_samples.ndim!=3 or beta_samples.shape[1]!=len(y0):
        raise ValueError("Expected samples x states x features")
    noise=None
    if observation_sigma is not None:
        noise=np.broadcast_to(np.asarray(observation_sigma,dtype=float),y0.shape)
        if not np.isfinite(noise).all() or (noise<0).any():
            raise ValueError("State measurement std must be finite and nonnegative")
    rng=np.random.default_rng(random_state)
    paths=np.full((len(beta_samples),len(t),len(y0)),np.nan)
    failures=[]
    evaluate_features=_feature_evaluator(feature_library)
    for i,beta in enumerate(beta_samples):
        def rhs(tt,yy):
            return beta @ evaluate_features(yy)
        try:
            sol=solve_ivp(rhs,(t[0],t[-1]),y0,t_eval=t,rtol=1e-7,atol=1e-9)
            values = np.asarray(sol.y).T
            if values.ndim == 2 and len(values):
                valid = np.isfinite(values).all(axis=1)
                count = int(np.flatnonzero(~valid)[0]) if not valid.all() else len(values)
                paths[i, :count] = values[:count]
                if noise is not None:
                    paths[i, :count] += rng.normal(size=values[:count].shape) * noise
            if not sol.success or not np.isfinite(paths[i]).all():
                raise RuntimeError(sol.message)
        except (ValueError,RuntimeError,FloatingPointError,OverflowError) as exc:
            reached = np.flatnonzero(np.isfinite(paths[i]).all(axis=1))
            last = int(reached[-1]) if len(reached) else -1
            failures.append({"draw": i, "reason": str(exc),
                             "last_valid_time": float(t[last]) if last >= 0 else None,
                             "first_missing_time": float(t[last + 1]) if last + 1 < len(t) else None})
        completed = i + 1
        if progress_every and (completed % progress_every == 0 or completed == len(beta_samples)):
            print(f"Posterior trajectories {completed}/{len(beta_samples)} draws processed "
                  f"({len(failures)} failed)", flush=True)
    if failures and not allow_failed:
        raise RuntimeError(f"{len(failures)}/{len(paths)} trajectory integrations failed: {failures[:3]}")
    return paths,failures

def forecast_summary(paths, failures, times):
    """Summarize failures, surviving draws, and pointwise trajectory quantiles.

    Quantiles use available draws at each output time. The summary also
    reports how they change over nested subsets of the ensemble."""
    # Represent times with zero surviving draws as JSON null.
    probabilities = [.025, .5, .975]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        bands = np.nanquantile(paths, probabilities, axis=0)
        sensitivity = []
        # Compare nested draw subsets on the same output grid.
        for count in sorted({max(1, len(paths)//4), max(1, len(paths)//2), len(paths)}):
            subset = np.nanquantile(paths[:count], probabilities, axis=0)
            common = np.isfinite(subset) & np.isfinite(bands)
            displacement = float(np.sqrt(np.mean((subset[common]-bands[common])**2))) if common.any() else None
            sensitivity.append({"draws": count, "rms_quantile_change_from_full": displacement,
                                "failure_probability": sum(f["draw"] < count for f in failures)/count})
    return {
        "draws": len(paths), "failed_integrations": len(failures),
        "failure_probability": len(failures) / len(paths),
        "failures": failures, "time": np.asarray(times).tolist(),
        "available_draws": np.isfinite(paths).all(axis=2).sum(axis=0).tolist(),
        "probabilities": probabilities,
        "pointwise_quantiles": np.where(np.isfinite(bands), bands.astype(object), None).tolist(),
        "draw_count_sensitivity": sensitivity,
    }
