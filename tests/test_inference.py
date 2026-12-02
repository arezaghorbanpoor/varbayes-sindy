"""Check prior and guide compatibility, posterior draws, and optimizer state.

Short seeded fits isolate initialization, coordinate transforms, and
fit-to-fit reproducibility.
"""
import unittest
import importlib.util
from unittest.mock import patch
import numpy as np
AVAILABLE=all(importlib.util.find_spec(m) is not None for m in ("torch","pyro","pysindy"))
if AVAILABLE:
    import torch
    import pyro
    from pyro.poutine.util import site_is_subsample
    from varbayes_sindy.estimator import VarBayesSindy
    from varbayes_sindy.guides import HorseshoeGuide

@unittest.skipUnless(AVAILABLE,"PyTorch/Pyro/PySINDy unavailable")
class InferenceTests(unittest.TestCase):
    """Verify guide compatibility and optimizer invariants."""

    def _linear_regression_data(self):
        """Return a two-feature design and its one-equation derivative target."""
        x=np.c_[np.ones(30),np.linspace(-1,1,30)]
        return x,(1.+2*x[:,1])[:,None]
    def _fit_optimizer(self, **kwargs):
        """Fit a small, seeded optimizer and allow per-test configuration overrides."""
        options=dict(warm_up=False,num_steps=3,warm_steps=3,
                     vi_kwargs={"num_samples":8},random_state=5)
        options.update(kwargs)
        return VarBayesSindy(**options).fit(*self._linear_regression_data())
    def test_families(self):
        for family in ("StudentT","Laplace","Horseshoe","SpikeSlab"):
            with self.subTest(family=family):
                opt=self._fit_optimizer(prior_type=family+"Prior",custom_guide=family+"Guide")
                self.assertEqual(opt.beta_samples.shape,(8,1,2))
                self.assertEqual(opt.sigma_samples.shape,(8,))
                self.assertTrue(np.isfinite(opt.losses_).all())
    def test_warm_guides(self):
        for guide in ("AutoNormal","AutoDelta","AutoMultivariateNormal","AutoLowRankMultivariateNormal"):
            with self.subTest(guide=guide):
                opt=self._fit_optimizer(warm_up=True,guide_type=guide)
                self.assertEqual(opt.coef_.shape,(1,2))
    def test_spike_warm(self):
        for whiten in (False, True):
            with self.subTest(whiten=whiten):
                opt = self._fit_optimizer(
                    warm_up=True, guide_type="AutoDelta", whiten_features=whiten,
                    prior_type="SpikeSlabPrior", custom_guide="SpikeSlabGuide",
                )
                self.assertEqual(opt.coef_.shape, (1, 2))
    def test_alias(self):
        self._fit_optimizer(warm_up=True,prior_type="HorseShoePrior",custom_guide="HorseShoeGuide")
    def test_state_isolation(self):
        with pyro.get_param_store().scope():
            pyro.param("sentinel",torch.tensor(7.))
            first=self._fit_optimizer()
            before=first.sample_posterior(5,13)
            self._fit_optimizer(prior_type="LaplacePrior",custom_guide="LaplaceGuide")
            after=first.sample_posterior(5,13)
            np.testing.assert_array_equal(before["beta"],after["beta"])
            self.assertEqual(set(pyro.get_param_store().keys()),{"sentinel"})
    def test_repeat_fit(self):
        opt=self._fit_optimizer()
        expected=opt.beta_samples.copy()
        opt.fit(*self._linear_regression_data())
        np.testing.assert_array_equal(expected,opt.beta_samples)
    def test_noise_parameters_distinct(self):
        with pyro.get_param_store().scope():
            guide=HorseshoeGuide(1,2)
            guide(torch.zeros(1, 2), torch.zeros(1, 1))
            before=pyro.param("sigma_loc").detach().clone()
            with torch.no_grad():
                pyro.param("tau_loc").add_(2.)
            self.assertTrue(torch.equal(before,pyro.param("sigma_loc")))
    def test_debias_separation(self):
        opt=self._fit_optimizer(unbias=True,threshold=0)
        np.testing.assert_allclose(opt.coef_,[[1.,2.]],atol=1e-5)
        np.testing.assert_allclose(opt.posterior_mean_coef_, opt.param_state_["params"]["beta_loc"].detach().numpy() / opt.scale_)
        np.testing.assert_array_equal(opt.debiased_coef_,opt.coef_)
    def test_whitened_cold_start_preserves_prior_and_sigma_floor(self):
        initial = np.array([[-.25, -.25]])
        with patch("numpy.linalg.lstsq", side_effect=AssertionError("least-squares fit")):
            opt = self._fit_optimizer(
                warm_up=True, continue_after_warm=False, guide_type="AutoMultivariateNormal",
                guide_kwargs={"init_scale": .02}, whiten_features=True, sigma_floor=.25,
                warm_steps=1, learning_rate_warm=1e-8, initial_guess=initial,
            )
        with pyro.get_param_store().scope(opt.param_state_):
            median = opt.guide.median(opt._fit_x_, opt._fit_y_)
            transform = opt._coefficient_transform
            beta = transform.inv(median["beta"]).detach()
            trace = pyro.poutine.trace(pyro.poutine.condition(
                opt._pyro_model, data=median
            )).get_trace(opt._fit_x_, opt._fit_y_)
        np.testing.assert_allclose(beta.numpy() / opt.scale_, initial, atol=1e-6)
        base_log_prob = pyro.distributions.StudentT(2., 0., .1).log_prob(beta).sum()
        jacobian = transform.log_abs_det_jacobian(beta, median["beta"]).sum()
        torch.testing.assert_close(
            trace.nodes["beta"]["fn"].log_prob(median["beta"]), base_log_prob - jacobian,
        )
        torch.testing.assert_close(
            trace.nodes["obs"]["fn"].base_dist.scale,
            (median["sigma"] + .25).expand(opt._fit_y_.shape),
        )
        self.assertTrue(np.all(opt.sigma_samples >= .25))
        self.assertTrue(np.all(opt.sample_posterior(8)["sigma"] >= .25))
    def test_target_scaled_qr_preserves_the_physical_model(self):
        x, y = self._linear_regression_data()
        y *= 40
        options = dict(warm_up=False, num_steps=1, whiten_features=True,
                       initial_guess=np.zeros((1, 2)), vi_kwargs={"num_samples": 8})
        models = [VarBayesSindy(scale_qr_by_targets=value, **options).fit(x, y)
                  for value in (False, True)]
        beta = torch.tensor([[.7, -1.8]])
        original_density = pyro.distributions.StudentT(2., 0., .1).log_prob(beta).sum()
        coordinates = []
        for opt in models:
            transform = opt._coefficient_transform
            latent = transform(beta)
            coordinates.append(latent)
            sites = {"beta": latent, "sigma": torch.tensor(.4)}
            trace = pyro.poutine.trace(pyro.poutine.condition(
                opt._pyro_model, data=sites
            )).get_trace(opt._fit_x_, opt._fit_y_)
            torch.testing.assert_close(
                trace.nodes["obs"]["fn"].base_dist.loc, opt._fit_x_ @ beta.T,
            )
            torch.testing.assert_close(
                trace.nodes["beta"]["fn"].log_prob(latent)
                + transform.log_abs_det_jacobian(beta, latent).sum(),
                original_density,
            )
        torch.testing.assert_close(coordinates[1] * np.sqrt(np.mean(y ** 2)), coordinates[0])

    def test_whitened_custom_guides_match_prior_sites(self):
        x, first = self._linear_regression_data()
        y = np.column_stack((first[:, 0], 2. - x[:, 1]))
        for family in ("StudentT", "Laplace", "Horseshoe", "SpikeSlab"):
            with self.subTest(family=family):
                optimizer = VarBayesSindy(
                    prior_type=family + "Prior", custom_guide=family + "Guide",
                    warm_up=False, num_steps=3, whiten_features=True, sigma_floor=.005,
                    initial_guess=np.zeros((2, 2)), vi_kwargs={"num_samples": 8},
                )
                with patch("numpy.linalg.lstsq", side_effect=AssertionError("least-squares fit")):
                    optimizer.fit(x, y)
                self.assertEqual(optimizer.beta_samples.shape, (8, 2, 2))
                self.assertTrue(np.isfinite(optimizer.losses_).all())
                posterior = optimizer.sample_posterior(8)
                self.assertTrue(np.isfinite(posterior["beta"]).all())
                self.assertTrue(np.all(posterior["sigma"] > .005))
                with pyro.get_param_store().scope(optimizer.param_state_):
                    args = (optimizer._fit_x_, optimizer._fit_y_)
                    guide_trace = pyro.poutine.trace(optimizer.guide).get_trace(*args)
                    replay = pyro.poutine.replay(optimizer._pyro_model, trace=guide_trace)
                    model_trace = pyro.poutine.trace(replay).get_trace(*args)
                guide_sites = {name for name in guide_trace.stochastic_nodes
                               if not site_is_subsample(guide_trace.nodes[name])}
                model_sites = {name for name in model_trace.stochastic_nodes
                               if not site_is_subsample(model_trace.nodes[name])}
                self.assertEqual(guide_sites, model_sites)
                for name in guide_sites:
                    self.assertEqual(guide_trace.nodes[name]["fn"].event_shape,
                                     model_trace.nodes[name]["fn"].event_shape)
                    self.assertTrue(bool(model_trace.nodes[name]["fn"].support.check(
                        guide_trace.nodes[name]["value"]).all()))
                self.assertIsInstance(guide_trace.nodes["sigma"]["fn"], pyro.distributions.LogNormal)
                self.assertTrue(torch.isfinite(guide_trace.log_prob_sum()))
                self.assertTrue(torch.isfinite(model_trace.log_prob_sum()))
                if family == "SpikeSlab":
                    # The marginalized prior must sum both branches in the
                    # feature basis, then include the coordinate Jacobian.
                    prior = optimizer.prior_
                    transform = optimizer._coefficient_transform
                    beta_site = guide_trace.nodes["beta"]["value"]
                    beta = transform.inv(beta_site)
                    tau = guide_trace.nodes["tau"]["value"]
                    spike = pyro.distributions.Normal(0., prior.spike_scale).log_prob(beta)
                    slab = pyro.distributions.Normal(0., prior.slab_scale / tau.sqrt()).log_prob(beta)
                    mixture = torch.logaddexp(spike + torch.log1p(-prior.p_slab), slab + prior.p_slab.log())
                    jacobian = transform.log_abs_det_jacobian(beta, beta_site).sum()
                    torch.testing.assert_close(
                        model_trace.nodes["beta"]["fn"].log_prob(beta_site), mixture.sum() - jacobian,
                    )


    def test_collapsed_prior_marginals(self):
        from scipy.special import gammaln
        from scipy.stats import multivariate_normal

        from varbayes_sindy.collapsed_vi import CollapsedVI
        from varbayes_sindy.priors import HorseshoePrior, LaplacePrior, StudentTPrior

        design = np.array([[1., -.5], [1., .7], [1., 1.2], [1., 1.9]])
        targets = np.array([[.1, -.3], [.2, .7], [1., .8], [.6, .4]])
        priors = (HorseshoePrior(2, 2, sparsity_coef_tau0=.04, slab_shape_nu=5., slab_shape_s=.7),
                  StudentTPrior(2, 2, student_t_df=3.5, student_t_scale=.7),
                  LaplacePrior(2, 2, laplace_scale=.3))
        for prior in priors:
            with self.subTest(prior=type(prior).__name__):
                model = CollapsedVI(design, targets, np.ones(2), prior, .1, 1.4)
                position = model._initial_parameters()[0] + np.linspace(-.2, .2, model.n_scales)
                log_joint, gradient = model._log_joint(position)
                excess = np.exp(position[model.residual_index])
                sigma = excess + .1
                local = np.exp(position[model.residual_index + 1:]).reshape(2, 2)
                if isinstance(prior, HorseshoePrior):
                    tau, slab = np.exp(position[:2])
                    variance = 1. / (1. / (tau * local)**2 + 1. / slab)
                    a = prior.slab_shape_nu / 2.
                    rate = a * prior.slab_shape_s**2
                    positive_log_prior = (
                        np.log(2. / (np.pi * prior.sparsity_coef_tau0))
                        - np.log1p((tau / prior.sparsity_coef_tau0)**2)
                        + a * np.log(rate) - gammaln(a) - (a + 1) * np.log(slab) - rate / slab
                        + (np.log(2. / np.pi) - np.log1p(local**2)).sum()
                    )
                else:
                    if isinstance(prior, StudentTPrior):
                        a = rate = prior.student_t_df / 2.
                        variance = prior.student_t_scale**2 / local
                    else:
                        a, rate = 1., 1. / (2 * prior.laplace_scale**2)
                        variance = local
                    positive_log_prior = (a * np.log(rate) - gammaln(a)
                                          + (a - 1.) * np.log(local) - rate * local).sum()
                likelihood = sum(multivariate_normal.logpdf(
                    y, mean=np.zeros(len(y)), cov=(design * d) @ design.T + sigma**2 * np.eye(len(y)),
                ) for y, d in zip(targets.T, variance))
                expected = likelihood + positive_log_prior + np.log(1.4) - 1.4 * excess + position.sum()
                np.testing.assert_allclose(log_joint, expected, atol=1e-10)
                step = np.eye(model.n_scales) * 1e-5
                numeric = [(model._log_joint(position + h)[0] - model._log_joint(position - h)[0]) / 2e-5
                           for h in step]
                np.testing.assert_allclose(gradient, numeric, atol=1e-6)

    def test_collapsed_fit_and_sample(self):
        from unittest.mock import patch

        # Duplicate feature columns test the conditional posterior in a
        # direction that the derivative data cannot identify.
        signal = np.linspace(-1., 1., 36)
        design = np.column_stack((np.ones_like(signal), signal, signal))
        for prior in ("HorseshoePrior", "StudentTPrior", "LaplacePrior"):
            with self.subTest(prior=prior):
                optimizer = VarBayesSindy(
                    collapsed_vi=True, prior_type=prior, sigma_floor=.05,
                    num_steps=25, learning_rate=.02, vi_kwargs={"num_samples": 16},
                )
                with patch("numpy.linalg.lstsq", side_effect=AssertionError("least-squares initialization")):
                    optimizer.fit(design, 2. * signal)
                self.assertIsNone(optimizer.initial_guess)
                self.assertEqual(optimizer.fitted_guide_, "CollapsedVI")
                self.assertTrue(np.isfinite(optimizer.losses_).all())
                self.assertEqual(optimizer.beta_samples.shape, (16, 1, 3))
                self.assertEqual(optimizer.predict(design).shape, (36, 1))
                draws = optimizer.sample_posterior(8, random_state=1)
                np.testing.assert_array_equal(draws["beta"], optimizer.sample_posterior(8, random_state=1)["beta"])
                self.assertEqual(draws["sigma"].shape, (8,))
                self.assertTrue((draws["sigma"] >= .05).all())
        with self.assertRaisesRegex(ValueError, "collapsed_vi supports"):
            VarBayesSindy(collapsed_vi=True, prior_type="SpikeSlabPrior").fit(design, signal)

    def test_invalid_options(self):
        for options in (dict(continue_after_warm=False),dict(normalize_columns=True),
                        dict(custom_guide="HorseshoeGuide"),dict(num_steps=0),
                        dict(sigma_floor=-1.),dict(custom_guide_kwargs={"init_scale": 0.}),
                        dict(vi_kwargs={"lr_decay":1.1})):
            with self.subTest(options=options),self.assertRaises(ValueError):
                self._fit_optimizer(**options)
    def test_map_warning(self):
        with self.assertWarns(UserWarning):
            opt=self._fit_optimizer(warm_up=True,continue_after_warm=False,guide_type="AutoDelta")
        self.assertTrue(opt.posterior_is_point_mass_)
        np.testing.assert_array_equal(opt.beta_samples[0],opt.beta_samples[-1])

if __name__=="__main__":
    unittest.main()
