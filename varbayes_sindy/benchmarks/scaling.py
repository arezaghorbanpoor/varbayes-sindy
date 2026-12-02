"""Measure numerical cost across designs of different shapes and conditioning.

Tall designs compare VI interval endpoints with an importance-sampling
reference. Wide designs compare the conditional SVD calculation with an
observation-space solve at fixed scales.
"""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from varbayes_sindy import VarBayesSindy
from varbayes_sindy.lv_reference import student_t_posterior_reference
from varbayes_sindy.examples.example_utils import resolved_settings


def run(n, p, k, condition, args):
    """Benchmark VI fits on a tall design against a Student-t reference."""
    rng = np.random.default_rng(args.seed)
    u = np.linalg.qr(rng.normal(size=(n,p)))[0]
    v = np.linalg.qr(rng.normal(size=(p,p)))[0]
    x = (u * (np.sqrt(n) / np.geomspace(1., condition, p))) @ v.T
    y = x @ rng.normal(0,.1,size=(p,k)) + rng.normal(0,.1,size=(n,k))
    row = {"n": n, "p": p, "k": k, "condition": float(np.linalg.cond(x)), "seed": args.seed}
    try:
        ref = student_t_posterior_reference(x, y, np.ones(p), sigma_floor=.01, noise_rate=1.,
                                            prior_df=2., prior_scale=.1, draws=args.reference_draws)
    except RuntimeError as error:
        return {**row, "reference_failure": str(error)}
    intervals = ref["coefficient_intervals"]
    width = intervals[...,2] - intervals[...,0]
    row["reference_ess"] = ref["effective_sample_size"]
    row["fits"] = []
    for collapsed in (False, True):
        common = dict(warm_up=False, collapsed_vi=collapsed, normalize_data=False, sigma_floor=.01,
                      learning_rate=.01, precision="float64", random_state=args.seed,
                      vi_kwargs={"num_particles": 2, "num_samples": args.draws})
        VarBayesSindy(**{**common, "num_steps": 1, "vi_kwargs": {"num_samples": 2}}).fit(x,y)
        for steps in sorted(set(args.steps)):
            started = perf_counter()
            fit = VarBayesSindy(num_steps=steps, **common).fit(x,y)
            elapsed = perf_counter()-started
            candidate = np.moveaxis(np.quantile(fit.beta_samples,[.025,.5,.975],axis=0),0,-1)
            error = float(np.max(abs(candidate-intervals)/width[...,None]))
            row["fits"].append({"backend":fit.fitted_guide_, "steps":steps, "seconds":elapsed,
                                "max_endpoint_error_in_reference_widths":error,
                                "meets_tolerance":error <= args.tolerance, "optimizer":resolved_settings(fit)})
            if error <= args.tolerance:
                break
    return row


def compare_wide(n, p, k, condition, args):
    """Compare conditional means and runtimes with an observation-space Woodbury solve."""
    from scipy.linalg import cho_factor, cho_solve
    from varbayes_sindy.collapsed_vi import CollapsedVI
    from varbayes_sindy.priors import StudentTPrior
    rng = np.random.default_rng(args.seed)
    u = np.linalg.qr(rng.normal(size=(n,n)))[0]
    v = np.linalg.qr(rng.normal(size=(p,n)))[0]
    x = (u * np.geomspace(1., 1./condition, n)) @ v.T
    y = rng.normal(size=(n,k))
    variance = np.exp(rng.normal(size=(k,p)))
    sigma = .1
    model = CollapsedVI(x,y,np.ones(p),StudentTPrior(k,p),.01,1)
    def observation_space():
        means, diagonal = [], []
        for d, target in zip(variance, y.T):
            cross = x*d
            factor = cho_factor(cross @ x.T + sigma**2*np.eye(n))
            means.append(cross.T @ cho_solve(factor, target))
            diagonal.append(d - (cross * cho_solve(factor, cross)).sum(axis=0))
        return np.array(means), np.array(diagonal)
    def singular_space():
        mean, _, _, _, second, *_ = model._conditional_moments(np.log(variance), sigma)
        return mean, second*variance - mean**2
    row = {"n":n, "p":p, "k":k, "condition":condition, "sigma":sigma, "experiment":"wide_conditional"}
    arrays = []
    for label, method in (("woodbury",observation_space), ("svd",singular_space)):
        method()
        started = perf_counter()
        for _ in range(5):
            moments = method()
        row[label+"_mean_seconds"] = (perf_counter() - started)/5
        arrays.append(moments)
    row["max_mean_difference"] = float(np.max(abs(arrays[0][0]-arrays[1][0])))
    row["max_variance_difference"] = float(np.max(abs(arrays[0][1]-arrays[1][1])))
    return row


def main():
    """Run the design grid and write tolerance and timing results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default, help_text in (
        ("n", [100, 400], "design row counts"),
        ("p", [2, 4], "feature counts"),
        ("k", [1, 2], "derivative target counts"),
        ("steps", [250, 1000, 3000], "VI budgets for tall designs"),
    ):
        parser.add_argument("--"+name, type=int, nargs="+", default=default, help=help_text)
    parser.add_argument("--conditions", type=float, nargs="+", default=[1.,5.],
                        help="design condition numbers to compare (default: %(default)s)")
    parser.add_argument("--reference-draws", type=int, default=50000,
                        help="importance-sampling proposal draws for the tall-design reference")
    parser.add_argument("--draws", type=int, default=1000,
                        help="posterior draws per tall-design fit (default: %(default)s)")
    parser.add_argument("--tolerance", type=float, default=.25,
                        help="allowed endpoint error as a fraction of reference interval width")
    parser.add_argument("--seed", type=int, default=101,
                        help="simulation and inference seed (default: %(default)s)")
    parser.add_argument("--output", type=Path, required=True,
                        help="JSON path for timing and accuracy results")
    args = parser.parse_args()
    if min(*args.n, *args.p, *args.k, *args.steps) < 1 or min(args.conditions)<1 or set(args.n) & set(args.p):
        parser.error("Use unequal n and p, positive dimensions and steps, and condition >= 1")
    rows = [(run if n > p else compare_wide)(n,p,k,cond,args) for n,p,k,cond in product(args.n,args.p,args.k,args.conditions)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"tolerance":args.tolerance, "runs":rows}, indent=2, allow_nan=False)+"\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
