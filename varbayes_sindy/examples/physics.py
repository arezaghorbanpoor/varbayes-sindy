"""Check the learned vector field and held-out dynamics against known physics."""
import numpy as np
from scipy.signal import find_peaks


def orbit_metrics(system, model, t, reference, path):
    """Return system-specific diagnostics for a fitted field and held-out orbit.

    reference holds the clean orbit. path holds the integrated point forecast
    when the solve succeeds, or None when only field diagnostics are available.
    """
    metrics = {}
    if system == "lv":
        if path is not None:
            metrics["positive"] = bool(np.all(path > 0))
            if metrics["positive"]:
                x, y = path.T
                invariant = .2*x - np.log(x) + .3*y - np.log(y)
                metrics["max_first_integral_drift"] = float(np.max(abs(invariant-invariant[0])))
    elif system == "ddo":
        x, v = reference.T
        dx, dv = model.predict(reference).T
        balance = (x+5*x**3)*dx + v*dv + .1*v**2
        metrics["energy_balance_rmse"] = float(np.sqrt(np.mean(balance**2)))
        metrics["energy_balance_rmse_by_amplitude"] = []
        amplitudes = np.array([.25, .75, 1.5])
        phase = np.linspace(0, 2*np.pi, 64, endpoint=False)
        for amplitude in amplitudes:
            x, v = amplitude*np.array([np.cos(phase), np.sin(phase)])
            dx, dv = model.predict(np.column_stack((x,v))).T
            metrics["energy_balance_rmse_by_amplitude"].append(
                [float(amplitude), float(np.sqrt(np.mean(((x+5*x**3)*dx + v*dv + .1*v**2)**2)))])
    elif system == "dnp":
        angles = np.array([.1, .5, 1., 2., 3.])
        acceleration = model.predict(np.column_stack((angles, np.zeros_like(angles))))[:, 1]
        metrics["angle"] = angles.tolist()
        metrics["restoring_acceleration_error"] = (acceleration + 5*np.sin(angles)).tolist()
    elif system in ("vdpo", "fn"):
        for label, series in (("observed", reference), ("predicted", path)):
            if series is None:
                continue
            peaks = find_peaks(series[:,0], prominence=.1)[0]
            metrics[label+"_peak_times"] = t[peaks].tolist()
            metrics[label+"_mean_period"] = float(np.mean(np.diff(t[peaks]))) if len(peaks)>1 else None
            tail = series[len(series)//2:,0]
            metrics[label+"_late_half_range"] = .5*float(np.ptp(tail))
        if system == "vdpo" and metrics["observed_mean_period"]:
            from scipy.spatial import cKDTree
            from varbayes_sindy.prediction import integrate_coefficient_draws
            period = metrics["observed_mean_period"]
            cycle = reference[t >= t[-1]-period]
            cycle_tree = cKDTree(cycle)
            offset = 1.15 * cycle[0]
            grid = np.linspace(0, 3*period, 361)
            predicted, failures = integrate_coefficient_draws(
                model.optimizer.coef_[None], model.feature_library, offset, grid, allow_failed=True)
            valid = np.isfinite(predicted[0]).all(axis=1)
            distance = cycle_tree.query(predicted[0, valid])[0]
            tolerance = .05 * np.linalg.norm(np.ptp(cycle, axis=0))
            within = np.zeros(len(grid), dtype=bool)
            within[valid] = distance <= tolerance
            dwell = 30  # Require approximately one quarter-period within the distance tolerance.
            starts = np.flatnonzero(np.convolve(within.astype(int), np.ones(dwell), "valid") == dwell)
            metrics["perturbed_cycle_return"] = {"initial_state": offset.tolist(), "distance_tolerance": tolerance,
                "required_dwell": float((dwell-1)*(grid[1]-grid[0])),
                "first_return_time": float(grid[starts[0]]) if starts.size else None,
                "completed": not failures}
        if system == "fn":
            voltage = np.linspace(-2., 2., 41)
            nullcline = np.column_stack((voltage, (voltage+.7)/.8))
            metrics["slow_nullcline_rate_rmse"] = float(np.sqrt(np.mean(model.predict(nullcline)[:,1]**2)))
    elif system == "lorenz":
        reflection = np.array([-1., -1., 1.])
        defect = model.predict(reference*reflection) - reflection*model.predict(reference)
        metrics["symmetry_defect_rms"] = float(np.sqrt(np.mean(defect**2)))
        for label, series in (("observed", reference), ("predicted", path)):
            if series is None:
                continue
            metrics[label+"_positive_lobe_fraction"] = float(np.mean(series[:,0]>0))
            metrics[label+"_state_mean"] = series.mean(axis=0).tolist()
            metrics[label+"_state_std"] = series.std(axis=0).tolist()
        if path is not None:
            metrics["first_unit_rmse"] = float(np.sqrt(np.mean((path[t<=t[0]+1]-reference[t<=t[0]+1])**2)))
    return metrics
