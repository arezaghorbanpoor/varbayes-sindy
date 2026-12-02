"""Coefficient priors for sparse Bayesian derivative regression.

Each prior assigns scales in the feature basis after column normalization.
When the optimizer uses QR coordinates, the coefficient distribution
includes the transformation Jacobian. Local shrinkage still refers to
individual feature columns.
"""

import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule
import torch
from typing import Tuple


def _sample_coefficients(distribution, shape, transform):
    """Expose independent coefficient elements or one QR-transformed matrix event."""
    n_targets, n_features = shape
    if transform is not None:
        independent = distribution.expand(shape).to_event(1)
        return pyro.sample("beta", dist.TransformedDistribution(independent, [transform]).to_event(1))
    with pyro.plate("targets_beta", n_targets, dim=-2):
        with pyro.plate("features_beta", n_features, dim=-1):
            return pyro.sample("beta", distribution)

class HorseshoePrior(PyroModule):
    """Regularized horseshoe prior with global and local shrinkage.

    Parameters
    ----------
    n_targets, n_features : int
        Number of derivative equations and candidate library terms.
    sparsity_coef_tau0 : float, default=0.01
        Scale of the half-Cauchy prior on global shrinkage.
    slab_shape_nu, slab_shape_s : float, default=4 and 2
        Slab degrees of freedom and scale. The implied variance follows an
        inverse-Gamma distribution.
    **kwargs
        Arguments forwarded to PyroModule.
    """
    def __init__(
            self,
            n_targets,
            n_features,
            sparsity_coef_tau0: float = 0.01,
            slab_shape_nu: float = 4,
            slab_shape_s: float = 2,
            **kwargs
    ):

        super().__init__(**kwargs)

        if sparsity_coef_tau0 <= 0:
            raise ValueError("sparsity_coef_tau0 must be positive")
        if slab_shape_nu <= 0:
            raise ValueError("slab_shape_nu must be positive")
        if slab_shape_s <= 0:
            raise ValueError("slab_shape_s must be positive")

        self.n_targets = n_targets
        self.n_features = n_features
        self.sparsity_coef_tau0 = sparsity_coef_tau0
        self.slab_shape_nu = slab_shape_nu
        self.slab_shape_s = slab_shape_s

    def forward(self, coefficient_transform=None):
        """Sample coefficients, optionally expressed in the supplied QR coordinates."""
        tau = pyro.sample("tau", dist.HalfCauchy(torch.tensor(self.sparsity_coef_tau0, dtype=torch.float32)))
        c_sq = pyro.sample("c_sq",
                           dist.InverseGamma(
                               torch.tensor(self.slab_shape_nu / 2),
                               (torch.tensor(self.slab_shape_nu / 2)) * torch.tensor(self.slab_shape_s) ** 2
                           )
                           )

        beta = _sample_reg_horseshoe(tau, c_sq, (self.n_targets, self.n_features), coefficient_transform)

        return beta

# See PySINDy v2.0.0, pysindy/optimizers/sbr.py, for the corresponding
# regularized-horseshoe sampler. The original MIT notice is reproduced
# in LICENSES/PySINDy-MIT.txt and described in THIRD_PARTY_NOTICES.md.
def _sample_reg_horseshoe(tau: float, c_sq: float, shape: Tuple[int, ...], coefficient_transform=None):
    """Sample coefficients conditional on global shrinkage and slab scales."""

    n_targets, n_features = shape

    with pyro.plate("targets_lamb", n_targets, dim=-2):
        with pyro.plate("features_lamb", n_features, dim=-1):
            lamb = pyro.sample("lambda", dist.HalfCauchy(torch.tensor(1.0)))


    lamb_squiggle = (torch.sqrt(c_sq) * lamb) / (torch.sqrt(c_sq + tau ** 2 * lamb ** 2))

    distribution = dist.Normal(
        torch.zeros_like(lamb_squiggle), torch.sqrt(lamb_squiggle ** 2 * tau ** 2),
    )
    return _sample_coefficients(distribution, shape, coefficient_transform)


class StudentTPrior(PyroModule):
    """Independent zero-centered Student-t coefficients.

    Parameters
    ----------
    n_targets, n_features : int
        Number of derivative equations and candidate library terms.
    student_t_df : float, default=2.
        Positive degrees of freedom.
    student_t_scale : float, default=0.1
        Positive scale in the scaled feature basis.
    **kwargs
        Arguments forwarded to PyroModule.
    """
    def __init__(
            self,
            n_targets,
            n_features,
            student_t_df: float = 2.0,
            student_t_scale: float = 0.1,
            **kwargs
    ):

        super().__init__(**kwargs)

        if student_t_df <= 0 or student_t_scale <= 0:
            raise ValueError("student_t_df or student_t_scale must be positive")

        self.student_t_df = student_t_df
        self.student_t_scale = student_t_scale
        self.n_targets = n_targets
        self.n_features = n_features

    def forward(self, coefficient_transform=None):
        """Sample coefficients, optionally expressed in the supplied QR coordinates."""
        distribution = dist.StudentT(
            torch.tensor(self.student_t_df),
            torch.zeros(self.n_targets, self.n_features),
            torch.full((self.n_targets, self.n_features), self.student_t_scale),
        )
        return _sample_coefficients(distribution, (self.n_targets, self.n_features), coefficient_transform)


class LaplacePrior(PyroModule):
    """Independent zero-centered Laplace coefficients.

    Parameters
    ----------
    n_targets, n_features : int
        Number of derivative equations and candidate library terms.
    laplace_scale : float, default=0.1
        Positive Laplace scale in the scaled feature basis.
    **kwargs
        Arguments forwarded to PyroModule.
    """
    def __init__(
            self,
            n_targets,
            n_features,
            laplace_scale: float = 0.1,
            **kwargs
    ):
        super().__init__(**kwargs)

        if laplace_scale <= 0:
            raise ValueError("laplace_scale must be positive")

        self.n_targets = n_targets
        self.n_features = n_features
        self.laplace_scale = laplace_scale

    def forward(self, coefficient_transform=None):
        """Sample coefficients, optionally expressed in the supplied QR coordinates."""
        distribution = dist.Laplace(0., self.laplace_scale)
        return _sample_coefficients(distribution, (self.n_targets, self.n_features), coefficient_transform)


class SpikeSlabPrior(PyroModule):
    """Continuous spike-and-slab coefficient prior.

    Parameters
    ----------
    n_targets, n_features : int
        Number of derivative equations and candidate library terms.
    p_slab : float, default=0.1
        Probability of the slab component, between zero and one.
    slab_df : float, default=2.
        Degrees of freedom of the marginal slab distribution.
    slab_scale : float, default=0.1
        Scale of the slab before mixing over its shared precision.
    spike_scale : float, default=1e-5
        Standard deviation of the narrow Gaussian spike.
    **kwargs
        Arguments forwarded to PyroModule.

    Notes
    -----
    The slab is normal conditional on a Gamma-distributed precision. The
    model enumerates coefficient indicators in the scaled feature basis and
    integrates them out in the QR formulation.
    """
    def __init__(
            self,
            n_targets,
            n_features,
            p_slab: float = 0.1,
            slab_df: float = 2.0,
            slab_scale: float = 0.1,
            spike_scale: float = 1e-5,
            **kwargs
    ):
        super().__init__(**kwargs)

        if p_slab < 0 or p_slab > 1:
            raise ValueError("p_slab must be between 0 and 1")
        if slab_df <= 0 or slab_scale <= 0 or spike_scale <= 0:
            raise ValueError("slab_df, slab_scale, and spike_scale must be positive")

        self.p_slab = torch.tensor(p_slab)
        self.slab_df = torch.tensor(slab_df)
        self.slab_scale = torch.tensor(slab_scale)
        self.spike_scale = torch.tensor(spike_scale)
        self.n_targets = n_targets
        self.n_features = n_features

    def forward(self, coefficient_transform=None):
        """Sample coefficients, optionally expressed in the supplied QR coordinates."""
        tau = pyro.sample("tau", dist.Gamma(0.5 * self.slab_df, 0.5 * self.slab_df))
        slab_variance = self.slab_scale**2 / tau
        if coefficient_transform is not None:
            # Marginalize the indicator in feature space before applying the joint QR map.
            mixing = dist.Categorical(logits=torch.stack((torch.log1p(-self.p_slab), self.p_slab.log())))
            scales = torch.stack((self.spike_scale, torch.sqrt(slab_variance)))
            components = dist.Normal(torch.zeros_like(scales), scales)
            mixture = dist.MixtureSameFamily(mixing, components)
            return _sample_coefficients(mixture, (self.n_targets, self.n_features), coefficient_transform)

        with pyro.plate("targets_beta", self.n_targets, dim=-2):
            with pyro.plate("features_beta", self.n_features, dim=-1):
                z = pyro.sample("z", dist.Bernoulli(self.p_slab), infer={"enumerate": "parallel"})
                variance = z * slab_variance + (1 - z) * (self.spike_scale ** 2)

                beta = pyro.sample("beta", dist.Normal(0, torch.sqrt(variance)))

        return beta
