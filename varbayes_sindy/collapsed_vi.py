"""Marginal Gaussian calculations and log-scale inference for collapsed VI."""

import numpy as np
from pyro.optim.clipped_adam import ClippedAdam
from scipy.special import expit, gammaln
import torch

from varbayes_sindy.priors import HorseshoePrior, LaplacePrior, StudentTPrior


COLLAPSIBLE_PRIORS = (HorseshoePrior, StudentTPrior, LaplacePrior)


class CollapsedVI:
    """Fit a factorized lognormal approximation for the positive model scales.

    The normalized library and derivative observations can have any number
    of columns and targets. Each supported prior is Gaussian conditional on
    continuous positive scales. The coefficient posterior is reconstructed
    from its Gaussian conditional for each joint draw of those scales.
    """

    def __init__(self, design, targets, feature_scale, prior, sigma_floor, noise_rate, residual_scales=None):
        if not isinstance(prior, COLLAPSIBLE_PRIORS):
            raise ValueError("CollapsedVI requires a supported continuous scale-mixture prior")
        self.prior = prior
        self.feature_scale = feature_scale
        self.sigma_floor = sigma_floor
        self.noise_rate = noise_rate
        self.n_samples, self.n_features = design.shape
        self.n_targets = targets.shape[1]
        self.coefficient_shape = (self.n_targets, self.n_features)
        self.residual_index = 2 if isinstance(prior, HorseshoePrior) else 0
        self.n_scales = self.residual_index + 1 + self.n_targets * self.n_features

        # Compute the orthogonal residual directly to avoid cancellation
        # when the derivative targets nearly lie in the design space.
        basis, self.upper = np.linalg.qr(design, mode="reduced")
        projected = basis.T @ targets
        self.residual_scales = (np.ones(self.n_targets) if residual_scales is None
                                else np.asarray(residual_scales, dtype=float))
        self.projected = projected.T / self.residual_scales[:, None]
        self.orthogonal_sse = np.square((targets - basis @ projected) / self.residual_scales).sum()

    def _initial_parameters(self):
        """Initialize lognormal factors for the positive model scales."""
        location = np.zeros(self.n_scales)
        if isinstance(self.prior, HorseshoePrior):
            location[:2] = (np.log(.1), np.log(4.))
        elif isinstance(self.prior, LaplacePrior):
            location[1:] = np.log(2 * self.prior.laplace_scale**2)
        log_scale = np.full(self.n_scales, np.log(.5))
        log_scale[self.residual_index] = np.log(.02)
        return np.stack((location, log_scale))

    def _log_coefficient_variance(self, position):
        """Return conditional prior log variances in the normalized basis."""
        local = position[self.residual_index + 1:].reshape(self.coefficient_shape)
        if isinstance(self.prior, HorseshoePrior):
            log_unregularized = 2. * (position[0] + local)
            return -np.logaddexp(-log_unregularized, -position[1])
        if isinstance(self.prior, StudentTPrior):
            # A Student-t coefficient is Gaussian conditional on a Gamma
            # precision multiplier. Its variance is scale squared divided by that multiplier.
            return 2. * np.log(self.prior.student_t_scale) - local
        # Exponential mixing of the conditional Gaussian variance gives a Laplace prior.
        return local

    def _conditional_moments(self, log_variance, sigma):
        """Solve each ridge problem in prior-standardized singular coordinates.

        The observation-space singular values determine the log determinant,
        the residual trace and the contraction along identifiable directions.
        Thin right vectors suffice when there are more features than rows.
        """
        prior_sd = np.exp(.5 * log_variance)
        u, singular, vt = np.linalg.svd(self.upper * (prior_sd / self.residual_scales[:, None])[:, None, :],
                                         full_matrices=False)
        denominator = np.hypot(singular, sigma)
        shrink = singular / denominator
        remaining = sigma / denominator
        rotated_y = (u.swapaxes(-1, -2) @ self.projected[..., None])[..., 0]
        standardized_mean = (vt.swapaxes(-1, -2)
                             @ (rotated_y * shrink / denominator)[..., None])[..., 0]
        mean = standardized_mean * prior_sd
        residual_quad = self.orthogonal_sse / sigma**2 + np.square(rotated_y / denominator).sum()
        log_det_ratio = 2 * (np.log(denominator) - np.log(sigma)).sum()
        # Express the diagonal conditional covariance relative to the prior variance.
        var_fraction = np.einsum("kij,ki->kj", vt**2, remaining**2)
        if vt.shape[1] < vt.shape[2]:
            var_fraction += np.maximum(0., 1. - (vt**2).sum(axis=1))
        noise_score = (self.orthogonal_sse / sigma**2
                       + np.square(rotated_y / denominator * remaining).sum()
                       + np.square(shrink).sum())
        return mean, prior_sd, vt, remaining, standardized_mean**2 + var_fraction, residual_quad, log_det_ratio, noise_score

    @staticmethod
    def _innovation(noise, prior_sd, vt, remaining):
        """Map standard-normal noise into the conditional coefficient covariance.

        For wide designs, retain the innovation in the feature-space null space.
        """
        rotated = (vt @ noise[..., None])[..., 0]
        component = (vt.swapaxes(-1, -2) @ (remaining * rotated)[..., None])[..., 0]
        if vt.shape[1] < vt.shape[2]:
            component += noise - (vt.swapaxes(-1, -2) @ rotated[..., None])[..., 0]
        return prior_sd * component

    def _gaussian_conditional(self, log_variance, sigma):
        """Return mean and a factor F with covariance F.T @ F per target."""
        mean, sd, vt, remaining, *_ = self._conditional_moments(log_variance, sigma)
        factor = remaining[..., None] * vt * sd[:, None, :]
        if vt.shape[1] < vt.shape[2]:
            complement = np.eye(vt.shape[2]) - vt.swapaxes(-1, -2) @ vt
            factor = np.concatenate((factor, complement * sd[:, None, :]), axis=1)
        return mean, factor

    def _scale_prior(self, position, variance_gradient):
        """Return the log density and gradient of the transformed scale prior.

        The coefficient likelihood gradient is passed in with respect to
        each log prior variance and chained back to the scale coordinates.
        """
        if isinstance(self.prior, HorseshoePrior):
            log_tau = position[0]
            log_slab = position[1]
            local = position[3:].reshape(self.coefficient_shape)
            shifted_tau = log_tau - np.log(self.prior.sparsity_coef_tau0)
            slab_shape = self.prior.slab_shape_nu / 2.
            slab_rate = slab_shape * self.prior.slab_shape_s**2
            inverse_slab = slab_rate * np.exp(-log_slab)
            density = (
                (local.size + 1) * np.log(2. / np.pi)
                + shifted_tau - np.logaddexp(0., 2. * shifted_tau)
                + (local - np.logaddexp(0., 2. * local)).sum()
                + slab_shape * np.log(slab_rate) - gammaln(slab_shape)
                - slab_shape * log_slab - inverse_slab
            )
            sensitivity = expit(log_slab - 2. * (log_tau + local))
            local_likelihood = 2. * sensitivity * variance_gradient
            gradient = np.r_[
                local_likelihood.sum() + 1. - 2. * expit(2. * shifted_tau),
                ((1. - sensitivity) * variance_gradient).sum() - slab_shape + inverse_slab,
                0.,
                (local_likelihood + 1. - 2. * expit(2. * local)).ravel(),
            ]
        else:
            local = position[1:]
            if isinstance(self.prior, StudentTPrior):
                shape = rate = self.prior.student_t_df / 2.
                local_likelihood = -variance_gradient.ravel()
            else:
                shape, rate = 1., 1. / (2. * self.prior.laplace_scale**2)
                local_likelihood = variance_gradient.ravel()
            exponent = rate * np.exp(local)
            density = (shape * np.log(rate) - gammaln(shape) + shape * local - exponent).sum()
            gradient = np.r_[0., local_likelihood + shape - exponent]
        return density, gradient

    def _log_joint(self, position):
        """Evaluate the marginal log joint and its gradient in log coordinates."""
        excess = np.exp(position[self.residual_index])
        sigma = excess + self.sigma_floor
        log_variance = self._log_coefficient_variance(position)
        _, _, _, _, second_moment, quadratic, logdet, noise_score = self._conditional_moments(
            log_variance, sigma
        )
        n_observations = self.n_samples * self.n_targets
        log_likelihood = -.5 * (
            n_observations * (np.log(2. * np.pi) + 2 * np.log(sigma)) + quadratic + logdet
            + 2 * self.n_samples * np.log(self.residual_scales).sum()
        )
        log_prior, gradient = self._scale_prior(position, .5 * (second_moment - 1.))
        log_prior += np.log(self.noise_rate) + position[self.residual_index] - self.noise_rate * excess
        gradient[self.residual_index] = (
            excess / sigma * (noise_score - n_observations)
            + 1. - self.noise_rate * excess
        )
        return log_likelihood + log_prior, gradient

    def _elbo(self, parameters, standard_draws):
        """Evaluate the scale ELBO and its reparameterization gradient."""
        location, log_scale = parameters
        offsets = np.exp(log_scale) * standard_draws
        values, gradients = zip(*(self._log_joint(draw) for draw in location + offsets))
        gradients = np.stack(gradients)
        entropy = log_scale.sum() + .5 * self.n_scales * (1. + np.log(2. * np.pi))
        gradient = np.stack((gradients.mean(axis=0), (gradients * offsets).mean(axis=0) + 1.))
        return np.mean(values) + entropy, gradient

    def fit(self, steps, learning_rate, options, rng):
        """Fit scale factors using the supplied VI training and progress options."""
        params = torch.nn.Parameter(torch.from_numpy(self._initial_parameters()))
        optimizer = ClippedAdam([params], lr=learning_rate, lrd=options.get("lr_decay", 1.))
        particle_count = options.get("num_particles", 1)
        progress_every = options.get("progress_every", 0)
        losses = np.empty(steps)
        history = {"log_scale_location": [], "log_scale_standard_deviation": []}
        for step in range(steps):
            draws = rng.standard_normal((particle_count, self.n_scales))
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    value, gradient = self._elbo(params.detach().numpy(), draws)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                raise FloatingPointError(f"Invalid collapsed ELBO at step {step + 1}") from exc
            if not np.isfinite(value) or not np.isfinite(gradient).all():
                raise FloatingPointError(f"Nonfinite collapsed ELBO at step {step + 1}")
            params.grad = torch.from_numpy(-gradient)
            optimizer.step()
            losses[step] = -value
            if step % 100 == 0 or step + 1 == steps:
                location, log_scale = params.detach().numpy()
                history["log_scale_location"].append(location.copy())
                history["log_scale_standard_deviation"].append(np.exp(log_scale))
                if not progress_every and options.get("verbose", False):
                    print(f"Step {step}, negative ELBO {-value:.6g}")
            completed = step + 1
            if progress_every and (completed % progress_every == 0 or completed == steps):
                print(f"SVI (collapsed) {completed}/{steps} steps, negative ELBO {-value:.6g}", flush=True)
        self.parameters_ = params.detach().numpy().copy()
        return losses, history

    def sample(self, count, rng):
        """Draw joint coefficients in physical units and effective residual scales.

        The accompanying conditional means allow a lower-variance estimate
        of the coefficient posterior mean from the same sampled scales.
        """
        location, log_scale = self.parameters_
        positions = location + np.exp(log_scale) * rng.standard_normal((count, self.n_scales))
        sigmas = self.sigma_floor + np.exp(positions[:, self.residual_index])
        beta = np.empty((count, *self.coefficient_shape))
        conditional_mean = np.empty_like(beta)
        for i, (position, sigma) in enumerate(zip(positions, sigmas)):
            mean, sd, vt, remaining, *_ = self._conditional_moments(
                self._log_coefficient_variance(position), sigma
            )
            innovation = self._innovation(rng.standard_normal(mean.shape), sd, vt, remaining)
            beta[i] = (mean + innovation) / self.feature_scale
            conditional_mean[i] = mean / self.feature_scale
        return {"beta": beta, "sigma": sigmas}, conditional_mean

