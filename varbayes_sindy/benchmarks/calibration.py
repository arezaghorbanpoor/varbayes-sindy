"""Check uncertainty over repeated simulated datasets.

The fixed-design experiments track interval coverage or simulation-based
calibration ranks. The Lotka–Volterra experiment compares preprocessing
and weak-form regression on noisy state trajectories.
"""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pysindy as ps

from varbayes_sindy import VarBayesSindy
from varbayes_sindy.examples.ex_LV import HELDOUT_STATE, TRUE_COEFFICIENTS, rhs
from varbayes_sindy.examples.example_utils import resolved_settings, simulate_trajectory
from varbayes_sindy.preprocessing import smooth_training_states, weak_regression


def calibration_data(mode, data_seed, initial_seed, samples, design_case, method, dt, noise, units):
    """Return training and held-out regressions, coefficient truth, and known SD.

    Fixed-design cases simulate rates directly. Trajectory cases draw three
    training initial conditions, perturb their states, and build derivative
    or weak-form regressions. Their shared residual SD is unspecified.
    """
    rng = np.random.default_rng(data_seed)
    if mode in ("sbc", "regression"):
        design = rng.normal(size=(samples, 4))
        if design_case == "correlated":
            design[:, -1] = design[:, 0] + .001 * design[:, -1]
        truth = (.1 * rng.standard_t(2, size=(2, 4)) if mode == "sbc"
                 else np.array([[1., 0., -.3, 0.], [0., .8, 0., .4]]))
        # The effective SD is the fixed floor plus an exponential draw in SBC mode.
        sigma = .01 + rng.exponential() if mode == "sbc" else .15
        heldout = rng.normal(size=(samples, 4))
        if design_case == "correlated":
            heldout[:, -1] = heldout[:, 0] + .001 * heldout[:, -1]
        rates = design @ truth.T + rng.normal(0, sigma, (samples, 2))
        return design, rates, truth, heldout, heldout @ truth.T, sigma
    t = np.arange(samples) * dt
    initial_rng = np.random.default_rng(initial_seed)
    library = ps.PolynomialLibrary(2)
    designs, rates = [], []
    # Declare the coordinates x'=units*x, y'=y before fitting the library.
    factors = np.array([units, 1.])
    for initial in initial_rng.uniform([1., 1.], [5., 5.], size=(3, 2)):
        clean = simulate_trajectory(rhs, initial, t)
        observed = (clean + rng.normal(0, noise, clean.shape)) * factors
        x = smooth_training_states(observed, 11 if method == "smoothed" else 0, times=t)
        features = np.asarray(library.fit_transform(x))
        if method == "weak":
            block, target = weak_regression(x, features, t, width=15)
        else:
            block, target = features, ps.FiniteDifference(order=2)(x, t)
        designs.append(block)
        rates.append(target)
    names = library.get_feature_names()
    truth = np.array([[terms.get(name, 0.) for name in names] for terms in TRUE_COEFFICIENTS])
    truth = truth * factors[:, None] / np.prod(factors**library.powers_, axis=1)
    test = simulate_trajectory(rhs, HELDOUT_STATE, t)
    reference = np.array([rhs(tt, xx) for tt, xx in zip(t, test)]) * factors
    design = np.vstack(designs)
    heldout = np.asarray(library.transform(test * factors))
    if design_case == "missing":
        keep = [i for i, name in enumerate(names) if name != "x0 x1"]
        design, heldout, truth = design[:, keep], heldout[:, keep], truth[:, keep]
    elif design_case == "correlated":
        # Add an exactly redundant linear combination of two existing features.
        def competitor(matrix):
            return np.column_stack((matrix, matrix[:, names.index("x0")] + .001 * matrix[:, names.index("x0^2")]))
        design, heldout = competitor(design), competitor(heldout)
        truth = np.pad(truth, ((0, 0), (0, 1)))
    return design, np.vstack(rates), truth, heldout, reference, None


def run_case(mode, backend, data_seed, inference_seed, initial_seed, method, design_case, args):
    """Fit one backend and record truth ranks, interval inclusion, and held-out error."""
    x, y, truth, test, rates, sigma = calibration_data(
        mode, data_seed, initial_seed, args.samples, design_case, method, args.dt, args.noise, args.units)
    opt = VarBayesSindy(collapsed_vi=backend == "collapsed", warm_up=False, sigma_floor=.01,
                 normalize_data=False, precision="float64", random_state=inference_seed, num_steps=args.steps,
                 learning_rate=.01, threshold=args.threshold, vi_kwargs={"num_samples": args.draws}).fit(x, y)
    low, high = np.quantile(opt.beta_samples, [.025, .975], axis=0)
    inside = (low <= truth) & (truth <= high)
    return {"mode": mode, "backend": backend, "data_seed": data_seed, "initial_seed": initial_seed,
            "inference_seed": inference_seed, "method": method, "design": design_case,
            "design_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            "targets_sha256": hashlib.sha256(y.tobytes()).hexdigest(), "truth": truth.tolist(),
            "covered": inside.tolist(), "coefficient_ranks": (opt.beta_samples < truth).sum(0).tolist(),
            "sigma_rank": None if sigma is None else int((opt.sigma_samples < sigma).sum()),
            "heldout_rate_rmse": float(np.sqrt(np.mean((test @ opt.sparse_coef_.T - rates)**2))),
            "settings": resolved_settings(opt)}


def summarize(rows):
    # Replicate inference seeds on the same observations before averaging datasets.
    """Average interval inclusion within each dataset, then across datasets."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        truth, covered = np.array(row["truth"]), np.array(row["covered"])
        for label, mask in (("active", truth != 0), ("inactive", truth == 0)):
            if mask.any():
                key = (row["mode"], row["backend"], row["method"], row["design"], label)
                grouped[key][(row["data_seed"], row["initial_seed"])].append(float(covered[mask].mean()))
    return [{"mode": k[0], "backend": k[1], "method": k[2], "design": k[3], "terms": k[4],
             "datasets": len(cases), "mean_dataset_coverage": float(np.mean([np.mean(v) for v in cases.values()]))}
            for k, cases in grouped.items()]


def main():
    """Run the requested calibration grid and write individual and aggregated results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sbc", "regression", "trajectory"), required=True,
                        help="prior-predictive SBC, fixed-coefficient regression, or noisy LV trajectories")
    parser.add_argument("--data-seeds", nargs="+", type=int, default=[11, 22, 33],
                        help="independent data simulation seeds (default: %(default)s)")
    parser.add_argument("--inference-seeds", nargs="+", type=int, default=[101],
                        help="optimizer seeds crossed with each simulated dataset (default: %(default)s)")
    parser.add_argument("--initial-seeds", nargs="+", type=int, default=[91],
                        help="seeds for LV training initial conditions (trajectory mode only)")
    parser.add_argument("--methods", nargs="+", choices=("raw","smoothed","weak"), default=["raw","smoothed","weak"],
                        help="data treatments in trajectory mode")
    parser.add_argument("--design", choices=("complete","correlated","missing"), default="complete",
                        help="feature design (missing-interaction case requires trajectory mode)")
    parser.add_argument("--backends", nargs="+", choices=("standard","collapsed"), default=["standard","collapsed"],
                        help="variational backends to compare")
    parser.add_argument("--samples", type=int, default=301,
                        help="rows in fixed-design modes or times per trajectory (default: %(default)s)")
    parser.add_argument("--dt", type=float, default=.05,
                        help="LV sampling interval in trajectory mode (default: %(default)s)")
    parser.add_argument("--noise", type=float, default=.05,
                        help="Gaussian state measurement noise SD in trajectory mode (default: %(default)s)")
    parser.add_argument("--units", type=float, default=1.,
                        help="multiplier for the first LV state in trajectory mode (default: %(default)s)")
    parser.add_argument("--threshold", type=float, default=.1,
                        help="physical coefficient cutoff for point predictions (default: %(default)s)")
    parser.add_argument("--steps", type=int, default=2000,
                        help="optimization steps per run (default: %(default)s)")
    parser.add_argument("--draws", type=int, default=500,
                        help="posterior draws per run (default: %(default)s)")
    parser.add_argument("--output", type=Path, required=True,
                        help="JSON path for run settings, ranks, and coverage summaries")
    args = parser.parse_args()
    if args.mode != "trajectory" and args.design == "missing":
        parser.error("The missing interaction experiment uses trajectory data")
    if args.dt <= 0 or args.noise < 0 or args.units <= 0 or args.samples < 15:
        parser.error("Use positive dt and units, nonnegative noise, and at least 15 samples")
    methods = args.methods if args.mode == "trajectory" else ["fixed-design"]
    initial = args.initial_seeds if args.mode == "trajectory" else [None]
    rows = [run_case(args.mode, backend, data, inference, ic, method, args.design, args)
            for backend, data, inference, ic, method in product(args.backends, args.data_seeds,
                                                              args.inference_seeds, initial, methods)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"configuration": {**vars(args), "output": str(args.output)}, "runs": rows,
               "coverage": summarize(rows)}
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
