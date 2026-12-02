"""Feature scaling, coefficient unit conversions, and sparse support selection."""
import numpy as np

def scale_feature_columns(x, enabled=True):
    """Scale varying feature columns while retaining constant features.

    Parameters
    ----------
    x : array-like, shape (n_samples, n_features)
        Finite library matrix.
    enabled : bool, default=True
        Divide varying columns by their population standard deviation.
        Constant and numerically near-constant columns use unit scales.
        False uses unit scales for every column.

    Returns
    -------
    scaled : ndarray, shape (n_samples, n_features)
        Columnwise quotient ``x / scale``. No centering is applied.
    scale : ndarray, shape (n_features,)
        Column divisors. Divide fitted coefficients in the scaled basis by
        these values to obtain coefficients for the original library.
    """
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite 2D library matrix")
    scale = np.ones(x.shape[1])
    if enabled:
        # Use the range relative to the largest magnitude so the
        # near-constant criterion is independent of the column's units.
        magnitude = np.max(np.abs(x), axis=0)
        relative = x / np.where(magnitude == 0., 1., magnitude)
        variable = np.ptp(relative, axis=0) > 32 * np.finfo(float).eps
        limits = np.finfo(float)
        ordinary = variable & (magnitude > np.sqrt(limits.tiny)) & (magnitude < np.sqrt(limits.max / len(x)) / 2)
        scale[ordinary] = np.std(x[:, ordinary], axis=0)
        extreme = variable & ~ordinary
        spread = np.std(relative[:, extreme], axis=0) * magnitude[extreme]
        scale[extreme] = np.where(spread > 0., spread, magnitude[extreme])
        # A tiny spread around a small offset can itself be subnormal.
        underflow = variable & (scale == 0.)
        scale[underflow] = magnitude[underflow]
    return x/scale,scale

def summarize_coefficients(samples, threshold):
    """Threshold the mean of the posterior coefficient draws.

    Parameters
    ----------
    samples : array-like, shape (n_draws, n_targets, n_features)
        Coefficient values in physical units. The leading axis can contain
        posterior draws or conditional mean estimates.
    threshold : float
        Inclusive minimum absolute mean for retaining a term.

    Returns
    -------
    mean, sparse : ndarray, shape (n_targets, n_features)
        Raw mean and a separate copy with excluded terms set to zero.
    support : ndarray of bool, shape (n_targets, n_features)
        Mask of the retained terms.
    """
    mean=np.asarray(samples).mean(axis=0)
    support=np.abs(mean)>=threshold
    return mean,np.where(support,mean,0.),support


def select_effect_threshold(mean, training_design, validation_design, validation_targets,
                            cutoffs, target_units):
    """Select a dimensionless RMS effect cutoff on a separate validation trajectory.

    Score each term as |beta| times the feature RMS divided by its target
    scale. Choose the cutoff with the lowest scaled validation MSE, using
    the number of retained nonzero coefficients to break ties. Return the
    cutoff, validation MSE, support mask, and sparse coefficients.
    """
    mean, train, valid, target, units = [np.asarray(value, dtype=float) for value in
                                         (mean, training_design, validation_design, validation_targets, target_units)]
    cutoffs = np.asarray(cutoffs, dtype=float)
    if (mean.ndim != 2 or train.ndim != 2 or valid.ndim != 2 or not len(train) or not len(valid)
            or train.shape[1] != mean.shape[1] or valid.shape[1] != mean.shape[1]
            or target.shape != (len(valid),len(mean)) or units.shape != (len(mean),) or np.any(units <= 0)
            or cutoffs.ndim != 1 or not len(cutoffs) or np.any(cutoffs < 0)
            or not all(np.isfinite(a).all() for a in (mean,train,valid,target,units,cutoffs))):
        raise ValueError("Provide aligned finite arrays, nonnegative cutoffs and positive target units")
    effects = abs(mean) * np.sqrt(np.mean(train**2, axis=0)) / units[:,None]
    candidates = []
    for cutoff in sorted(set(cutoffs), reverse=True):
        mask = effects >= cutoff
        sparse = np.where(mask, mean, 0.)
        loss = np.mean(((valid @ sparse.T - target) / units)**2)
        candidates.append((float(loss), int(np.count_nonzero(sparse)), float(cutoff), mask, sparse))
    loss, _, cutoff, mask, coefficients = min(candidates, key=lambda row: row[:2])
    return {"cutoff": cutoff, "validation_mse": loss, "support": mask, "coefficients": coefficients}
