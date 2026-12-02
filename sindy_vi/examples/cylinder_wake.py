"""Fit a rotationally equivariant wake model to two-mode POD trajectories.

The two proper orthogonal decomposition (POD) coordinates share one cubic
normal form. Training transients inform the coefficients. Held-out
trajectories check amplitudes and frequencies at other initial conditions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from sindy_vi import SBR_VI
from sindy_vi.examples.example_utils import resolved_settings


def terms(q):
    """Evaluate the four shared terms q, Jq, r²q, and r²Jq.

    J rotates the two-component state by 90 degrees. The output has shape
    (n_times, 2, 4), with time, component, and term on successive axes."""
    jq = np.column_stack((-q[:, 1], q[:, 0]))
    r2 = np.sum(q**2, axis=1, keepdims=True)
    return np.stack((q, jq, r2*q, r2*jq), axis=-1)


def cycle_properties(beta):
    """Summarize cycle existence, stability, and properties across coefficient draws.

    Each row follows the order (linear growth, linear angular frequency,
    cubic growth, cubic angular frequency). Amplitude, frequency in cycles
    per time unit, and radial exponent intervals condition on cycle existence.
    """
    mu, omega, a, b = beta.T
    has_cycle = (mu * a < 0)
    stable = has_cycle & (mu > 0)
    r2 = -mu[has_cycle] / a[has_cycle]
    def interval(v):
        return np.quantile(v, [.025, .5, .975]).tolist() if len(v) else None
    return {"linear_growth_rate": interval(mu), "cycle_probability": float(has_cycle.mean()),
            "stable_cycle_probability": float(stable.mean()), "cycle_draw_count": int(has_cycle.sum()),
            "amplitude_given_cycle": interval(np.sqrt(r2)),
            "frequency_given_cycle": interval(abs(omega[has_cycle] + b[has_cycle]*r2) / (2*np.pi)),
            "radial_stability_exponent_given_cycle": interval(-2*mu[has_cycle])}


def score_trajectory(t, q, beta):
    """Integrate the fitted field from the first held-out state and score the path.

    Estimate the late amplitude and frequency over the final quarter of the
    sampled trajectory. Return None for forecast diagnostics if the solve fails.
    """
    def field(_, state):
        return terms(state[None, :])[0] @ beta
    sol = solve_ivp(field, (t[0], t[-1]), q[0], t_eval=t, rtol=1e-7, atol=1e-9)
    tail = slice(len(t)*3//4, None)
    def late_metrics(values):
        r = np.linalg.norm(values[tail], axis=1)
        phase = np.unwrap(np.arctan2(values[tail, 1], values[tail, 0]))
        return {"amplitude": float(np.mean(r)), "frequency": float(abs(np.polyfit(t[tail], phase, 1)[0]) / (2*np.pi))}
    return {"initial_amplitude": float(np.linalg.norm(q[0])), "completed": bool(sol.success),
            "last_valid_time": float(sol.t[-1]), "observed_late": late_metrics(q),
            "predicted_late": late_metrics(sol.y.T) if sol.success else None,
            "rmse": float(np.sqrt(np.mean((sol.y.T-q)**2))) if sol.success else None}


def run(path, *, steps=2000, draws=1000, seed=101, floor=.001):
    """Fit the wake model from a NumPy archive and return a JSON-ready report.

    The input contains time, train, heldout, coordinates, and provenance.
    Training and held-out arrays have shape (n_runs, n_times, 2). Stack the
    two component equations into one regression so they share coefficients.
    """
    with np.load(path, allow_pickle=False) as data:
        t, train, heldout = (np.asarray(data[k], dtype=float) for k in ("time", "train", "heldout"))
        coordinates = str(data["coordinates"].item())
        provenance = str(data["provenance"].item())
    if (t.ndim != 1 or len(t) < 9 or not np.all(np.diff(t) > 0) or not np.isfinite(t).all()
            or any(q.ndim != 3 or q.shape[1:] != (len(t), 2) or not len(q) or not np.isfinite(q).all()
                   for q in (train, heldout)) or floor <= 0):
        raise ValueError("Expected finite train/heldout trajectories of shape (runs, times, 2) on an increasing grid and a positive floor")
    design = np.concatenate([terms(q).reshape(-1, 4) for q in train])
    target = np.concatenate([np.gradient(q, t, axis=0, edge_order=2).ravel() for q in train])
    optimizer = SBR_VI(collapsed_vi=True, sigma_floor=floor, threshold=0., num_steps=steps, learning_rate=.01,
                       random_state=seed, vi_kwargs={"num_samples": draws}).fit(design, target)
    return {"source": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "coordinates": coordinates, "provenance": provenance, "training_runs": len(train),
            "coefficient_order": ["linear_growth", "linear_angular_frequency", "cubic_growth", "cubic_angular_frequency"],
            "coefficients": optimizer.posterior_mean_coef_[0].tolist(),
            "intervals": cycle_properties(optimizer.beta_samples[:, 0]),
            "heldout": [score_trajectory(t, q, optimizer.posterior_mean_coef_[0]) for q in heldout],
            "optimizer": resolved_settings(optimizer)}


def main():
    """Read the POD archive path and print inference and held-out scores as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path,
                        help="NPZ with time, train, heldout, coordinates, and provenance")
    parser.add_argument("--steps", type=int, default=2000,
                        help="collapsed VI updates (default: %(default)s)")
    parser.add_argument("--draws", type=int, default=1000,
                        help="posterior coefficient draws (default: %(default)s)")
    parser.add_argument("--floor", type=float, default=.001,
                        help="positive floor on the derivative residual SD (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=101,
                        help="inference seed (default: %(default)s)")
    args = parser.parse_args()
    print(json.dumps(run(args.data, steps=args.steps, draws=args.draws, seed=args.seed, floor=args.floor),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
