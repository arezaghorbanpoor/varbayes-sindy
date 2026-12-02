"""Compare standard VI, collapsed VI, marginal HMC, and STLSQ on paired Lorenz data.

Each case uses the same feature matrix and derivative targets for all
methods. The default grid includes two clean and twelve noisy cases.
Use the CLI case, seed, and budget controls for a smaller run.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from importlib.metadata import version

# Set numerical thread limits before importing libraries for a CLI run.
if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pyro
from pyro.ops.stats import effective_sample_size, split_gelman_rubin
import pysindy as ps
from scipy.special import ndtri
from scipy.stats import rankdata
import torch


SEEDS = (987, 11)
NOISE_SD = .05
THRESHOLD = .1
VI_STEPS = 2000
COEFFICIENT_QUANTILES = [.025, .5, .975]
NOISY_CASES = ("derivatives_only", "features_only", "both")
HMC_REFINED = (900, 2100)


@dataclass
class RegressionData:
    """Keep the same library inputs and derivative targets for both methods."""

    times: np.ndarray
    states: np.ndarray
    targets: np.ndarray
    heldout: np.ndarray
    heldout_derivatives: np.ndarray
    library: ps.PolynomialLibrary
    truth: np.ndarray
    sigma_floor: float
    state_rmse: float
    derivative_rmse: float
    state_hash: str
    derivative_hash: str


def rmse(error):
    """Return the root mean squared error over all entries of a residual array."""
    return float(np.sqrt(np.mean(np.square(error))))


def make_regression_data(window, case, seed):
    """Build one of the factorial noise cases from the example simulator."""
    from varbayes_sindy.examples.ex_Lorenz import HELDOUT_STATE, INITIAL_STATE, TRUE_COEFFICIENTS, rhs, simulate_trajectory
    from varbayes_sindy.preprocessing import smooth_training_states

    times = np.linspace(0., 5., 601)
    clean = simulate_trajectory(rhs, INITIAL_STATE, times)
    heldout = simulate_trajectory(rhs, HELDOUT_STATE, times)
    exact = np.array([rhs(t, state) for t, state in zip(times, clean)])
    heldout_derivatives = np.array([rhs(t, state) for t, state in zip(times, heldout)])
    measured = clean + np.random.default_rng(seed).normal(scale=NOISE_SD, size=clean.shape)
    training = smooth_training_states(measured, window)
    states = training if case in ("features_only", "both") else clean
    targets = ps.FiniteDifference(order=2)(training, times) if case in ("derivatives_only", "both") else exact
    library = ps.PolynomialLibrary(degree=2, include_bias=True).fit(states)
    names = library.get_feature_names()
    truth = np.array([[terms.get(name, 0.) for name in names] for terms in TRUE_COEFFICIENTS])
    return RegressionData(
        times, states, targets, heldout, heldout_derivatives, library, truth,
        sigma_floor=1e-4 * rmse(exact),
        state_rmse=rmse(states - clean),
        derivative_rmse=rmse(targets - exact),
        state_hash=hashlib.sha256(states.tobytes()).hexdigest(),
        derivative_hash=hashlib.sha256(targets.tobytes()).hexdigest(),
    )


def score_posterior(mean, coefficient_draws, sigma_draws, data, rollout_draws=16):
    """Apply the shared cutoff and score coefficients and held-out predictions."""
    from varbayes_sindy.prediction import integrate_coefficient_draws

    sparse = np.where(np.abs(mean) >= THRESHOLD, mean, 0.)
    true_support = data.truth != 0
    selected = sparse != 0
    derivative_error = data.library.transform(data.heldout) @ sparse.T - data.heldout_derivatives
    paths, failures = integrate_coefficient_draws(
        sparse[None], data.library, data.heldout[0], data.times, allow_failed=True,
    )
    from varbayes_sindy.prediction import forecast_summary
    forecast = None
    if coefficient_draws is not None and rollout_draws:
        indices = np.random.default_rng(17).choice(len(coefficient_draws),
                    min(rollout_draws, len(coefficient_draws)), replace=False)
        started = time.perf_counter()
        ensemble, failed = integrate_coefficient_draws(coefficient_draws[indices], data.library,
                                                      data.heldout[0], data.times, allow_failed=True)
        forecast = forecast_summary(ensemble, failed, data.times)
        forecast.update(seconds=time.perf_counter() - started, draw_indices=indices.tolist(), subset_seed=17)
    first_unit = data.times <= 1.
    return {
        "coefficient_error_pct": float(100 * np.linalg.norm(sparse - data.truth) / np.linalg.norm(data.truth)),
        "extra": int((selected & ~true_support).sum()),
        "missing": int((true_support & ~selected).sum()),
        "heldout_derivative_rmse": rmse(derivative_error),
        "heldout_integration_success": not failures,
        "heldout_rmse_1": None if failures else rmse(paths[0][first_unit] - data.heldout[first_unit]),
        "heldout_rmse_5": None if failures else rmse(paths[0] - data.heldout),
        "posterior_mean": mean.tolist(),
        "coefficients": sparse.tolist(),
        "forecast": forecast,
        "coefficient_interval": None if coefficient_draws is None else np.quantile(coefficient_draws, COEFFICIENT_QUANTILES, axis=0).tolist(),
        "sigma_interval": None if sigma_draws is None else np.quantile(sigma_draws, COEFFICIENT_QUANTILES).tolist(),
    }


def fit_vi(data, seed, checkpoints, *, collapsed, draws, rollout_draws, prior_kwargs):
    """Fit one VI backend and score posterior snapshots at the requested steps."""
    from varbayes_sindy import VarBayesSindy
    from varbayes_sindy.examples.example_utils import resolved_settings

    snapshots = {}
    def checkpoint(optimizer, stage, step):
        if step in checkpoints[:-1]:
            with torch.random.fork_rng(devices=[]):
                sample = optimizer._draw_posterior(optimizer.guide, optimizer._fit_x_, optimizer._fit_y_, draws)
                location = pyro.param("beta_loc").detach()
                mean = optimizer._coefficient_transform.inv(location).numpy() / optimizer.scale_
                snapshots[step] = mean, sample

    optimizer = VarBayesSindy(
        prior_type="HorseshoePrior", custom_guide="HorseshoeGuide", prior_kwargs=prior_kwargs,
        warm_up=False, num_steps=checkpoints[-1], learning_rate=.02, threshold=THRESHOLD,
        whiten_features=True, scale_qr_by_targets=True, precision="float64", collapsed_vi=collapsed,
        sigma_floor=data.sigma_floor, random_state=seed, unbias=False,
        custom_guide_kwargs={"init_scale": .02}, training_callback=None if collapsed else checkpoint,
        vi_kwargs={"num_samples": draws, "num_particles": 2, "lr_decay": .9985},
    )
    started = time.perf_counter()
    optimizer.fit(np.asarray(data.library.transform(data.states)), data.targets)
    elapsed = time.perf_counter() - started
    snapshots[checkpoints[-1]] = optimizer.posterior_mean_coef_, {
        "beta": optimizer.beta_samples, "sigma": optimizer.sigma_samples}
    rows = []
    for steps, (mean, sample) in snapshots.items():
        scores = score_posterior(mean, sample["beta"], sample["sigma"], data, rollout_draws)
        rows.append({**scores, "steps": steps, "optimizer": resolved_settings(optimizer),
                     "total_fit_seconds_including_checkpoints": elapsed,
                     "last_100_mean_negative_elbo": float(optimizer.losses_[max(0, steps-100):steps].mean())})
    return rows


class MarginalModel:
    """HMC adapter for the production Gaussian scale-mixture likelihood."""

    def __init__(self, design, targets, floor, prior_kwargs=None):
        from varbayes_sindy.collapsed_vi import CollapsedVI
        from varbayes_sindy.priors import HorseshoePrior
        self.design, self.targets, self.floor = design, targets, floor
        self.n, self.p = design.shape
        self.k = targets.shape[1]
        self.prior_kwargs = prior_kwargs or {}
        self.prior = HorseshoePrior(self.k, self.p, **self.prior_kwargs)
        self.backend = CollapsedVI(design, targets, np.ones(self.p), self.prior, floor, 1.)
        self.orthogonal_sse = self.backend.orthogonal_sse
        self.dimension = self.backend.n_scales

    def evaluate(self, position, conditional_only=False):
        """Evaluate the log-scale HMC target or recover its coefficient conditional."""
        if not np.isfinite(position).all():
            return -np.inf, np.zeros_like(position)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                if conditional_only:
                    mean, factor = self.backend._gaussian_conditional(
                        self.backend._log_coefficient_variance(position), self.floor + np.exp(position[2]))
                    return mean, factor.swapaxes(-1, -2)
                return self.backend._log_joint(position)
        except (FloatingPointError, np.linalg.LinAlgError):
            if conditional_only:
                raise
            return -np.inf, np.zeros_like(position)

    def initialize(self, rng, chain):
        """Initialize one chain with dispersed shrinkage scales and a residual estimate."""
        tau = [.3, 1., 3., .6][chain]
        slab_var = [64., 300., 1500., 7000.][chain]
        # Use the orthogonal residual to initialize the excess noise scale.
        orthogonal_scale = np.sqrt(self.orthogonal_sse / ((self.n - self.p) * self.k))
        excess = max(self.floor / (self.n * self.k), orthogonal_scale - self.floor)
        return np.r_[np.log([tau, slab_var, excess]) + rng.normal(0, .4, 3),
                     rng.normal(1.8, 1.1, self.k * self.p)]

    def validate_with_pyro(self):
        """Cross-check the collapsed target against the project's actual joint."""
        from varbayes_sindy.priors import HorseshoePrior
        from varbayes_sindy.estimator import VarBayesSindy

        rng = np.random.default_rng(313)
        model = VarBayesSindy(sigma_floor=self.floor, prior_type="HorseshoePrior")
        model._coefficient_transform = None  # Same posterior expressed in scaled feature coordinates.
        model.prior_ = HorseshoePrior(self.k, self.p, **self.prior_kwargs)
        x, y = torch.tensor(self.design), torch.tensor(self.targets)
        offsets = []
        for i in range(4):
            position = self.initialize(rng, i)
            value, grad = self.evaluate(position)
            mean, inv_chol_t = self.evaluate(position, conditional_only=True)
            normal = rng.normal(size=(self.k, self.p))
            beta = mean + (inv_chol_t @ normal[..., None])[..., 0]
            values = dict(
                tau=torch.tensor(np.exp(position[0])),
                c_sq=torch.tensor(np.exp(position[1])),
                sigma=torch.tensor(np.exp(position[2])),
                **{"lambda": torch.tensor(np.exp(position[3:]).reshape(self.k, self.p))},
                beta=torch.tensor(beta),
            )
            trace = pyro.poutine.trace(pyro.poutine.condition(model._pyro_model, data=values)).get_trace(x, y)
            gaussian_log_conditional = (
                - .5 * np.square(normal).sum() - .5 * normal.size * np.log(2 * np.pi)
                - np.linalg.slogdet(inv_chol_t)[1].sum()
            )
            offsets.append(float(trace.log_prob_sum()) - gaussian_log_conditional + position.sum() - value)
            for axis in (0, 1, 2, 3, 11, 24):
                step = np.zeros_like(position)
                step[axis] = 1e-5
                measured = (self.evaluate(position + step)[0] - self.evaluate(position - step)[0]) / (2e-5)
                np.testing.assert_allclose(grad[axis], measured, rtol=2e-5, atol=1e-3)
        assert np.ptp(offsets) < 2e-3, offsets
        return float(np.ptp(offsets))


def refresh_global_scale(q, rng, tau0):
    """Slice-sample the global scale on a ridge with fixed local variances."""
    combined = q[0] + q[3:]

    def log_conditional(tau):
        shifted = tau - np.log(tau0)
        local = combined - tau
        return shifted - np.logaddexp(0., 2 * shifted) + (local - np.logaddexp(0., 2 * local)).sum()

    height = log_conditional(q[0]) - rng.exponential()
    left = q[0] - rng.random()
    right = left + 1.
    while log_conditional(left) > height:
        left -= 1.
    while log_conditional(right) > height:
        right += 1.
    while True:
        proposal = rng.uniform(left, right)
        if log_conditional(proposal) >= height:
            break
        if proposal < q[0]:
            left = proposal
        else:
            right = proposal
    updated = q.copy()
    updated[0] = proposal
    updated[3:] = combined - proposal
    return updated


def leapfrog(model, q, logp, gradient, preconditioner, step, rng, refined):
    """Propose and Metropolis-correct one randomized HMC trajectory."""
    momentum = rng.normal(size=q.shape)
    initial_energy = .5 * momentum @ momentum - logp
    proposal = q.copy()
    velocity = momentum + .5 * step * preconditioner * gradient
    limits = (9, 21) if refined else (7, 17)
    count = rng.integers(*limits)
    for i in range(count):
        proposal += step * preconditioner * velocity
        new_logp, new_gradient = model.evaluate(proposal)
        if not np.isfinite(new_logp) or not np.isfinite(new_gradient).all():
            return q, logp, gradient, 0., True
        velocity += (.5 if i == count - 1 else 1.) * step * preconditioner * new_gradient
    delta = initial_energy - (.5 * velocity @ velocity - new_logp)
    acceptance = np.exp(min(0., delta))
    if rng.random() < acceptance:
        return proposal, new_logp, new_gradient, acceptance, abs(delta) > 1000
    return q, logp, gradient, acceptance, abs(delta) > 1000


def sample_chain(model, coefficient_scale, warmup, draws, seed, chain, refined):
    """Adapt one chain during warmup, then return fixed-kernel draws."""
    rng = np.random.default_rng(seed)
    q = model.initialize(rng, chain)
    logp, gradient = model.evaluate(q)
    preconditioner = np.ones_like(q)
    log_step = np.log(.05)
    target_acceptance = .91 if refined else .85
    adaptation_window = warmup // 3
    warm_trace = []
    step_trace = []
    result = np.empty((draws, model.dimension))
    coefficients = np.empty((draws, model.k, model.p))
    conditional_means = np.empty_like(coefficients)
    n_bad = 0
    probabilities = []
    started = time.perf_counter()
    for i in range(warmup + draws):
        if refined:
            q = refresh_global_scale(q, rng, model.prior.sparsity_coef_tau0)
            logp, gradient = model.evaluate(q)
        step = np.exp(log_step) * rng.uniform(.85, 1.15)
        q, logp, gradient, acceptance, invalid = leapfrog(
            model, q, logp, gradient, preconditioner, step, rng, refined,
        )
        if i < warmup:
            warm_trace.append(q.copy())
            gain = .25 / (1 + (i % adaptation_window) / 50)**.5
            log_step = np.clip(log_step + gain * (acceptance - target_acceptance), -8, .5)
            step_trace.append(log_step)
            if i + 1 in (adaptation_window, 2 * adaptation_window):
                preconditioner = np.clip(np.std(warm_trace, axis=0, ddof=1), .25, 4.)
                warm_trace.clear()
                step_trace.clear()
            if i + 1 == warmup:
                log_step = np.mean(step_trace[len(step_trace)//2:])
        else:
            j = i - warmup
            result[j] = q
            conditional_mean, inverse_chol_t = model.evaluate(q, conditional_only=True)
            conditional_means[j] = conditional_mean / coefficient_scale
            innovation = (inverse_chol_t @ rng.normal(size=(model.k, model.p, 1)))[..., 0]
            coefficients[j] = (conditional_mean + innovation) / coefficient_scale
            n_bad += invalid
            probabilities.append(acceptance)
    print(f"  chain {chain + 1} of 4: mean acceptance {np.mean(probabilities):.2f}, "
          f"{n_bad} large energy errors, {time.perf_counter()-started:.1f}s", flush=True)
    return result, coefficients, conditional_means, n_bad, np.mean(probabilities)


def mcmc_diagnostics(draws):
    """Return rank-normalized split R-hat, bulk ESS, and tail ESS."""
    chains, count, p = draws.shape
    flatten = draws.reshape(chains * count, p)

    def rank_normalized(values):
        ranks = rankdata(values, axis=0)
        return ndtri((ranks - .375) / (chains * count + .25)).reshape(draws.shape)

    ranks = torch.tensor(rank_normalized(flatten))
    folded = torch.tensor(rank_normalized(np.abs(flatten - np.median(flatten, axis=0))))
    split = torch.cat((ranks[:, : count // 2], ranks[:, -(count // 2):]), dim=0)
    low, high = np.quantile(draws, [.05, .95], axis=(0, 1))
    tails = []
    for cutoff in (low, high):
        membership = torch.tensor(draws <= cutoff, dtype=torch.float64)
        membership = torch.cat((membership[:, : count // 2], membership[:, -(count // 2):]), dim=0)
        tails.append(effective_sample_size(membership).numpy())
    return (
        torch.maximum(split_gelman_rubin(ranks), split_gelman_rubin(folded)).numpy(),
        effective_sample_size(split).numpy(),
        np.minimum(*tails),
    )


def fit_mcmc(model, coefficient_scale, data, warmup, draws, rollout_draws, refined=False):
    """Run four separately initialized chains and score the sampled posterior."""
    started = time.perf_counter()
    results = [
        sample_chain(model, coefficient_scale, warmup, draws, 26379 + chain, chain, refined)
        for chain in range(4)
    ]
    chain_seconds = time.perf_counter() - started
    log_scales, coefficients, means, energy_errors, acceptances = (
        np.stack(column) for column in zip(*results)
    )
    physical = coefficients.reshape(4, draws, -1)
    rhat, bulk, tail = mcmc_diagnostics(np.concatenate((physical, log_scales), axis=-1))
    # Average the conditional means to reduce Monte Carlo noise in the
    # point estimate. Use the joint draws for interval quantiles.
    posterior_mean = means.mean(axis=(0, 1))
    sigma_samples = np.exp(log_scales[:, :, 2]) + model.floor
    scores = score_posterior(
        posterior_mean, coefficients.reshape(-1, model.k, model.p), sigma_samples.ravel(), data, rollout_draws,
    )
    # The third log-scale coordinate maps monotonically to the effective SD,
    # so its rank diagnostics also apply on the reported scale.
    n_beta = physical.shape[-1]
    reported = np.r_[np.arange(n_beta), n_beta + 2]
    def finite(value):
        return float(value) if np.isfinite(value) else None
    diagnostics_finite = bool(all(np.isfinite(metric).all() for metric in (rhat, bulk, tail)))
    return {
        **scores,
        "chain_seconds": chain_seconds, "chain_seeds": list(range(26379,26383)),
        "warmup_per_chain": warmup,
        "draws_per_chain": draws,
        "refined": refined, "diagnostics_finite": diagnostics_finite,
        "target_acceptance": .91 if refined else .85,
        "leapfrog_steps_inclusive": [9, 20] if refined else [7, 16],
        "step_jitter": [.85, 1.15], "global_scale_slice_updates": refined,
        "max_rhat": finite(rhat.max()),
        "min_bulk_ess": finite(bulk.min()),
        "min_tail_ess": finite(tail.min()),
        "max_rhat_reported": finite(rhat[reported].max()),
        "min_bulk_ess_reported": finite(bulk[reported].min()),
        "min_tail_ess_reported": finite(tail[reported].min()),
        "sampler_energy_errors": int(energy_errors.sum()),
        "mean_acceptance": float(acceptances.mean()),
        "posterior_sample_mean": coefficients.mean(axis=(0, 1)).tolist(),
    }


def compare_case(window, case, seed, vi_checkpoint_limit=10000, *, steps=VI_STEPS, draws=1000,
                 warmup=650, hmc_draws=1000, refine=True, inference_seed=None, rollout_draws=16,
                 prior_kwargs=None, floor_multiplier=1.):
    """Fit and score all four methods on one fixed design and derivative target."""
    from varbayes_sindy.numerics import scale_feature_columns

    data = make_regression_data(window, case, seed)
    data.sigma_floor *= floor_multiplier
    inference_seed = seed if inference_seed is None else inference_seed
    checkpoints = [steps]
    if case == "clean" and seed == 987:
        checkpoints.extend(v for v in (5000, 10000) if steps < v <= vi_checkpoint_limit)
    prior_kwargs = prior_kwargs or {}
    settings = dict(draws=draws, rollout_draws=rollout_draws, prior_kwargs=prior_kwargs)
    standard = fit_vi(data, inference_seed, checkpoints, collapsed=False, **settings)
    collapsed = fit_vi(data, inference_seed, [steps], collapsed=True, **settings)
    raw = np.asarray(data.library.transform(data.states))
    design, scale = scale_feature_columns(raw)
    model = MarginalModel(design, data.targets, data.sigma_floor, prior_kwargs)
    discrepancy = model.validate_with_pyro()
    first = fit_mcmc(model, scale, data, warmup, hmc_draws, rollout_draws)
    runs = [first]
    if refine and (not first["diagnostics_finite"] or first["sampler_energy_errors"] or first["max_rhat_reported"] > 1.01
                   or first["max_rhat"] > 1.03 or first["min_tail_ess"] < 150):
        runs.append(fit_mcmc(model, scale, data, *HMC_REFINED, rollout_draws, refined=True))
    reference = np.asarray(runs[-1]["coefficient_interval"])
    for row in [*standard, *collapsed]:
        interval = np.asarray(row["coefficient_interval"])
        widths = reference[2] - reference[0]
        row["versus_hmc"] = {}
        for name, mask in (("active", data.truth != 0), ("inactive", data.truth == 0)):
            valid = mask & (widths > 0)
            row["versus_hmc"][name] = {
                "median_width_ratio": float(np.median((interval[2]-interval[0])[valid] / widths[valid]))
                                      if valid.any() else None,
                "median_absolute_median_error": float(np.median(abs(interval[1]-reference[1])[mask]))}
    started = time.perf_counter()
    baseline = ps.STLSQ(threshold=THRESHOLD, alpha=0).fit(raw, data.targets)
    elapsed = time.perf_counter() - started
    return {"window": window, "case": case, "data_seed": seed, "inference_seed": inference_seed,
            "states_sha256": data.state_hash, "targets_sha256": data.derivative_hash,
            "design_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
            "shape_n_p_k": [*design.shape, data.targets.shape[1]], "precision": "float64",
            "versions": {k: version(k) for k in ("torch","pysindy","pyro-ppl","numpy","scipy","scikit-learn")},
            "feature_names": data.library.get_feature_names(), "state_input_rmse": data.state_rmse,
            "derivative_target_rmse": data.derivative_rmse, "fixed_sigma_floor": data.sigma_floor,
            "training_and_scoring_interval": [float(data.times[0]), float(data.times[-1])],
            "difference_order": 2 if case in ("derivatives_only", "both") else None,
            "floor_multiplier": floor_multiplier,
            "coefficient_threshold": THRESHOLD, "noise_sd": NOISE_SD if case != "clean" else 0.,
            "marginal_log_density_validation": discrepancy, "vi": standard, "collapsed_vi": collapsed,
            "mcmc": runs, "stlsq": {"fit_seconds": elapsed, "alpha": 0, "threshold": THRESHOLD,
                                   **score_posterior(baseline.coef_, None, None, data, 0)}}


def main():
    """Run the selected Lorenz cases and write one diagnostic JSON file per case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs/lorenz"),
                        help="write one JSON file per matched-data case (default: %(default)s)")
    parser.add_argument("--case", choices=("clean", *NOISY_CASES),
                        help="which parts of the regression use noisy measurements")
    parser.add_argument("--seed", type=int,
                        help="data seed (omit to use the built-in seed pair)")
    parser.add_argument("--inference-seed", type=int,
                        help="VI seed (defaults to the data seed for each case)")
    parser.add_argument("--window", type=int, choices=(0, 11),
                        help="smoothing window in samples (0 keeps raw states, omit to include both noisy treatments)")
    parser.add_argument("--clean-vi-steps", type=int, default=10000,
                        help="last allowed standard VI checkpoint for clean seed 987 (default: %(default)s)")
    parser.add_argument("--steps", type=int, default=VI_STEPS,
                        help="VI optimization budget for both methods before any standard VI checkpoints")
    parser.add_argument("--draws", type=int, default=1000,
                        help="posterior draws per VI fit or checkpoint (default: %(default)s)")
    parser.add_argument("--hmc-warmup", type=int, default=650,
                        help="initial warmup iterations per HMC chain (default: %(default)s)")
    parser.add_argument("--hmc-draws", type=int, default=1000,
                        help="initial retained draws per HMC chain (default: %(default)s)")
    parser.add_argument("--refine", action=argparse.BooleanOptionalAction, default=True,
                        help="run longer HMC chains if the initial diagnostics trigger refinement")
    parser.add_argument("--rollout-draws", type=int, default=16,
                        help="cap the trajectory subset per posterior (0 skips ensemble forecasts)")
    parser.add_argument("--floor-multiplier", type=float, default=1.,
                        help="multiply the default derivative residual SD floor (default: %(default)s)")
    parser.add_argument("--tau0", type=float, default=.01,
                        help="horseshoe global shrinkage prior scale (default: %(default)s)")
    parser.add_argument("--slab-df", type=float, default=4.,
                        help="horseshoe slab degrees of freedom (default: %(default)s)")
    parser.add_argument("--slab-scale", type=float, default=2.,
                        help="horseshoe slab scale (default: %(default)s)")
    args = parser.parse_args()
    if args.hmc_warmup < 9 or args.hmc_draws < 8 or min(args.steps,args.draws) < 1 or args.rollout_draws < 0 or args.floor_multiplier <= 0:
        parser.error("Require warmup >= 9, HMC draws >= 8, positive steps, draws and floor, and nonnegative rollout count")
    seeds = SEEDS if args.seed is None else (args.seed,)
    cases = [(0, "clean", seed) for seed in seeds]
    cases.extend((window, case, seed) for window in (0, 11) for case in NOISY_CASES for seed in seeds)
    selected = [
        (window, case, seed) for window, case, seed in cases
        if args.case in (None, case) and args.window in (None, window) and args.seed in (None, seed)
    ]
    if not selected:
        parser.error("The requested case, window, and seed do not match a benchmark run")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("This benchmark should run with CUDA disabled")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for window, case, seed in selected:
        print(f"Lorenz {case}, seed {seed}, smoothing window {window}", flush=True)
        result = compare_case(window, case, seed, args.clean_vi_steps, steps=args.steps, draws=args.draws,
                              warmup=args.hmc_warmup, hmc_draws=args.hmc_draws, refine=args.refine,
                              inference_seed=args.inference_seed, rollout_draws=args.rollout_draws,
                              floor_multiplier=args.floor_multiplier, prior_kwargs={"sparsity_coef_tau0": args.tau0,
                              "slab_shape_nu": args.slab_df, "slab_shape_s": args.slab_scale})
        destination = args.output_dir / f"window-{window}_{case}_seed-{seed}.json"
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        mcmc = result["mcmc"][-1]
        vi = result["vi"][0]
        print(
            f"  Relative coefficient error: VI {vi['coefficient_error_pct']:.6g}%, "
            f"MCMC {mcmc['coefficient_error_pct']:.6g}%; saved {destination}",
            flush=True,
        )


if __name__ == "__main__":
    main()
