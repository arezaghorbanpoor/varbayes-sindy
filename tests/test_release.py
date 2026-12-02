"""Regression checks for the numerical and scientific claims in the release."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyro
from sklearn.base import clone
import torch

from sindy_vi import SBR_VI
from sindy_vi.collapsed_vi import CollapsedVI
from sindy_vi.priors import StudentTPrior
from sindy_vi.numerics import scale_feature_columns
from sindy_vi.preprocessing import weak_regression, smooth_training_states
from sindy_vi.prediction import integrate_coefficient_draws
from sindy_vi.benchmarks import benchmark
from sindy_vi.examples.cylinder_wake import run as run_wake


class ReleaseTests(unittest.TestCase):
    """Exercise the optimizer, numerical kernels, and public entry points together."""
    def test_duplicate_and_nearly_collinear_conditional(self):
        plus, minus = np.array([1., 1.]), np.array([1., -1.])
        u, v = np.ones(4), np.array([1., -1., 1., -1.])
        for offset in (0., 1e-7):
            x = np.stack((u + offset*v, u - offset*v), axis=1)
            model = CollapsedVI(x, u[:, None], np.ones(2), StudentTPrior(1, 2), 0, 1)
            for sigma in (.1, 1e-6, 1e-8, 1e-9):
                with self.subTest(offset=offset, sigma=sigma):
                    mean, factor = model._gaussian_conditional(np.zeros((1, 2)), sigma)
                    np.testing.assert_allclose(mean[0], 4/(8+sigma**2), atol=5e-8, rtol=0)
                    for direction, eigenvalue in ((plus, 8.), (minus, 8.*offset**2)):
                        actual = np.square(factor[0] @ direction).sum()
                        np.testing.assert_allclose(actual, 2*sigma**2/(sigma**2+eigenvalue), rtol=4e-6)

    def test_wide_design_and_equation_scales(self):
        rng = np.random.default_rng(14)
        x, y = rng.normal(size=(3, 8)), rng.normal(size=(3, 2))
        variance = np.exp(rng.normal(size=(2, 8)))
        relative = np.array([1., 3.])
        m = CollapsedVI(x, y, np.ones(8), StudentTPrior(2, 8), .01, 1, relative)
        means, factors = m._gaussian_conditional(np.log(variance), .5)
        for i in range(2):
            d = np.diag(variance[i])
            cross = d @ x.T
            obs = x @ cross + (.5*relative[i])**2 * np.eye(3)
            np.testing.assert_allclose(means[i], cross @ np.linalg.solve(obs, y[:, i]))
            np.testing.assert_allclose(factors[i].T @ factors[i], d - cross @ np.linalg.solve(obs, cross.T))

    def test_arbitrary_constant_and_scale_aware_near_constant(self):
        x = np.column_stack((np.ones(601), np.full(601, .1), np.linspace(1, 1+1e-15, 601),
                             np.linspace(0, 1e-18, 601)))
        _, scale = scale_feature_columns(x)
        np.testing.assert_array_equal(scale[:3], 1.)
        self.assertGreater(scale[3], 0)
        self.assertLess(scale[3], 1e-18)
        values = np.array([[-1e290, -1e-290], [1e290, 1e-290]])
        scaled, _ = scale_feature_columns(values)
        np.testing.assert_allclose(scaled, [[-1.,-1.],[1.,1.]])

    def test_clone_and_guide_initialization_before_step(self):
        x = np.column_stack((np.ones(16), np.linspace(-1, 1, 16)))
        y = x @ [1., 2.]
        guess = np.array([2., 3.])
        for qr in (False, True):
            opt = SBR_VI(whiten_features=qr, initial_guess=guess, warm_steps=1, continue_after_warm=False,
                         sigma_floor=.1, vi_kwargs={"num_samples": 4})
            other = clone(opt)
            np.testing.assert_array_equal(other.get_params()["initial_guess"], guess)
            def check(guide, xt, yt, steps, lr, *, stage):
                guide(xt, yt)
                beta = guide.median(xt, yt)["beta"]
                if qr:
                    beta = other._coefficient_transform.inv(beta)
                np.testing.assert_allclose(beta.detach().numpy() / other.scale_, guess[None, :], atol=2e-6)
                return np.zeros(1), {}
            with patch.object(other, "_train", side_effect=check):
                other.fit(x, y)

    def test_cold_start_without_parent_ols(self):
        with patch("numpy.linalg.lstsq", side_effect=AssertionError("unused solve")):
            SBR_VI(warm_up=False, num_steps=1, sigma_floor=.1, vi_kwargs={"num_samples": 3}).fit(
                np.arange(10.)[:,None], np.arange(10.))

    def test_projected_likelihood_with_relative_scales(self):
        rng = np.random.default_rng(4)
        x, y = rng.normal(size=(31, 3)), rng.normal(size=(31, 2))
        values = {"beta": torch.tensor(rng.normal(size=(2, 3))), "sigma": torch.tensor(.3)}
        densities = []
        for use_projection in (True, False):
            opt = SBR_VI(warm_up=False, num_steps=1, precision="float64", residual_scales=[1., 2.],
                         projected_likelihood=use_projection, sigma_floor=.02, vi_kwargs={"num_samples": 3}).fit(x,y)
            trace = pyro.poutine.trace(pyro.poutine.condition(opt._pyro_model, data=values))
            densities.append(trace.get_trace(opt._fit_x_, opt._fit_y_).log_prob_sum().item())
        self.assertAlmostEqual(*densities, places=4)

    def test_weak_form_and_whitening(self):
        t = np.linspace(0, 1, 401)
        y = (1.+2*t)[:,None]
        design = np.ones_like(y)
        a,b = weak_regression(y, design, t, width=81)
        np.testing.assert_allclose(2*a,b, rtol=.001)
        cov = .3 + np.eye(len(a))
        aw,bw = weak_regression(y, design, t, width=81, residual_covariance=cov)
        np.testing.assert_allclose(np.linalg.cholesky(cov) @ aw, a)
        np.testing.assert_allclose(np.linalg.cholesky(cov) @ bw, b)
        with self.assertRaises(ValueError):
            smooth_training_states(y, 11, times=t**2)

    def test_partial_trajectory_retained(self):
        class Square:
            def transform(self, x):
                return x**2
        t = np.linspace(0,2,21)
        paths, failures = integrate_coefficient_draws(np.ones((1,1,1)), Square(), [1.], t, allow_failed=True)
        self.assertEqual(len(failures), 1)
        self.assertGreater(failures[0]["last_valid_time"], .5)
        self.assertTrue(np.isfinite(paths[0, 2, 0]))
        self.assertTrue(np.isnan(paths[0, -1, 0]))

    def test_lv_benchmark_entry(self):
        output = io.StringIO()
        args = ["benchmark", "--system", "lv", "--seeds", "11", "--steps", "1", "--draws", "5"]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(output):
            benchmark.main()
        rows = json.loads(output.getvalue())
        self.assertEqual([(r["noise"], r["exact_derivatives"], r["smoothing_window"]) for r in rows],
                         [(0., True, 0), (0., False, 0), (.05, False, 0)])

    def test_effect_cutoff_invariant_to_feature_and_target_units(self):
        from sindy_vi.numerics import select_effect_threshold
        rng = np.random.default_rng(11)
        train, val = rng.normal(size=(24,2)), rng.normal(size=(19,2))
        beta, y = np.array([[2., .01]]), (2 * val[:,0])[:,None]
        original = select_effect_threshold(beta, train, val, y, [0,.1], [1.])
        converted = select_effect_threshold(beta*10/[1.,100.], train*[1.,100.], val*[1.,100.],
                                            y*10, [0,.1], [10.])
        np.testing.assert_array_equal(original["support"], [[True, False]])
        np.testing.assert_array_equal(converted["support"], original["support"])

    def test_wake_transients_known_normal_form(self):
        t = np.linspace(0, 8, 401)
        def path(r0):
            radius = 1/np.sqrt(1+(r0**-2-1)*np.exp(-2*t))
            return radius[:,None] * np.column_stack((np.cos(2*t),np.sin(2*t)))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"normal_form.npz"
            np.savez(file, time=t, train=[path(.2),path(1.3)], heldout=[path(.55)],
                     coordinates="normalized synthesis", provenance="analytic Stuart-Landau trajectory")
            result = run_wake(file, steps=15, draws=16)
        self.assertTrue(result["heldout"][0]["completed"])
        self.assertEqual(result["training_runs"], 2)
        self.assertGreater(result["intervals"]["stable_cycle_probability"], .5)
