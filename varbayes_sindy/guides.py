"""Pyro guides for standard variational inference in sparse derivative regression.

Custom guides match the sample sites of their corresponding priors and use
a lognormal approximation for the excess residual standard deviation.
Automatic guides infer their latent layout from the model trace.
"""

import pyro
import pyro.distributions as dist
import torch
from pyro import poutine
from pyro.distributions import constraints
from pyro.infer.autoguide import (
    AutoDelta,
    AutoLowRankMultivariateNormal,
    AutoMultivariateNormal,
    AutoNormal,
)
from torch import nn


def make_autoguide(model, guide_type, guide_kwargs=None):
    """Construct the requested automatic guide.

    Parameters
    ----------
    model : callable
        Pyro model with a possible discrete coefficient indicator ``z``.
    guide_type : str
        Name of a supported automatic guide. See
        :class:`varbayes_sindy.VarBayesSindy`.
    guide_kwargs : dict or None, optional
        Arguments forwarded to the guide constructor.

    Returns
    -------
    guide : pyro.infer.autoguide.AutoGuide
        Guide constructed from a model view that hides ``z``.

    Raises
    ------
    ValueError
        If the guide name is unsupported.
    """
    choices = {
        cls.__name__: cls for cls in (
            AutoNormal, AutoDelta, AutoMultivariateNormal, AutoLowRankMultivariateNormal,
        )
    }
    if guide_type not in choices:
        raise ValueError(f"guide_type must be one of {tuple(choices)}")
    return choices[guide_type](poutine.block(model, hide=["z"]), **(guide_kwargs or {}))


class _CoefficientGuide(nn.Module):
    """Build shared coefficient and residual-scale variational parameters.

    Parameters
    ----------
    n_targets, n_features : int
        Number of equations and library terms.
    init_loc : torch.Tensor or None, optional
        Initial coefficient locations with shape (n_targets, n_features),
        expressed in the guide's coordinates. None starts at zero.
    init_scale : float, default=0.02
        Positive starting scale for the coefficient and lognormal residual
        guide parameters.
    matrix_event : bool, default=False
        Treat the coefficient matrix as one Pyro event when using the QR map.
    """

    def __init__(self, n_targets, n_features, *, init_loc=None, init_scale=.02, matrix_event=False):
        super().__init__()
        self.n_targets = n_targets
        self.n_features = n_features
        self.matrix_event = matrix_event
        self.init_loc = torch.zeros(n_targets, n_features) if init_loc is None else init_loc
        self.init_scale = init_scale

    def coefficient_parameters(self):
        """Register the learned location and positive scale matrices."""
        loc = pyro.param("beta_loc", self.init_loc.clone)
        scale = pyro.param(
            "beta_scale", lambda: torch.full_like(loc, self.init_scale),
            constraint=constraints.positive,
        )
        return loc, scale

    def sample_coefficients(self, distribution):
        """Match the model's matrix event or independent coefficient plates."""
        if self.matrix_event:
            return pyro.sample("beta", distribution.to_event(2))
        with pyro.plate("targets_beta", self.n_targets, dim=-2):
            with pyro.plate("features_beta", self.n_features, dim=-1):
                return pyro.sample("beta", distribution)

    def sample_sigma(self):
        """Sample the excess derivative residual standard deviation."""
        loc = pyro.param("sigma_loc", lambda: self.init_loc.new_zeros(()))
        scale = pyro.param(
            "sigma_scale", lambda: self.init_loc.new_tensor(self.init_scale),
            constraint=constraints.positive,
        )
        return pyro.sample("sigma", dist.LogNormal(loc, scale))


class HorseshoeGuide(_CoefficientGuide):
    """Use normal coefficient coordinates and lognormal shrinkage variables.

    In scaled feature coordinates, normal scales depend on the sampled
    shrinkage variables. In QR coordinates, the coefficient approximation is
    independent of those variables.
    """

    def forward(self, x, y):
        """Return a dictionary of Pyro draws keyed by model site name."""
        beta_loc, beta_scale = self.coefficient_parameters()
        tau_loc = pyro.param("tau_loc", lambda: x.new_tensor(-2.302585 if self.matrix_event else -4.605170))
        tau_scale = pyro.param("tau_scale", lambda: x.new_tensor(.5), constraint=constraints.positive)
        c_sq_loc = pyro.param("c_sq_loc", lambda: x.new_tensor(1.386294))
        c_sq_scale = pyro.param("c_sq_scale", lambda: x.new_tensor(.5), constraint=constraints.positive)
        tau = pyro.sample("tau", dist.LogNormal(tau_loc, tau_scale))
        c_sq = pyro.sample("c_sq", dist.LogNormal(c_sq_loc, c_sq_scale))

        lambda_loc = pyro.param("lambda_loc", lambda: torch.full_like(beta_loc, 0. if self.matrix_event else -2.))
        lambda_scale = pyro.param(
            "lambda_scale", lambda: torch.full_like(beta_loc, .5), constraint=constraints.positive,
        )
        with pyro.plate("targets_lamb", self.n_targets, dim=-2):
            with pyro.plate("features_lamb", self.n_features, dim=-1):
                lamb = pyro.sample("lambda", dist.LogNormal(lambda_loc, lambda_scale))

        # The non-QR guide uses the same feature-local shrinkage indices as the prior.
        if not self.matrix_event:
            beta_scale = beta_scale * (torch.sqrt(c_sq) * lamb * tau) / torch.sqrt(c_sq + tau**2 * lamb**2)
        beta = self.sample_coefficients(dist.Normal(beta_loc, beta_scale))
        return {"beta": beta, "tau": tau, "c_sq": c_sq, "lambda": lamb, "sigma": self.sample_sigma()}


class StudentTGuide(_CoefficientGuide):
    """Use independent Student-t coefficient coordinates with four degrees of freedom."""

    beta_df = 4.0

    def forward(self, x, y):
        """Return a dictionary of Pyro draws keyed by model site name."""
        loc, scale = self.coefficient_parameters()
        beta = self.sample_coefficients(dist.StudentT(self.beta_df, loc, scale))
        return {"beta": beta, "sigma": self.sample_sigma()}


class LaplaceGuide(_CoefficientGuide):
    """Use independent Laplace coefficient coordinates with learned locations and scales."""

    def forward(self, x, y):
        """Return a dictionary of Pyro draws keyed by model site name."""
        loc, scale = self.coefficient_parameters()
        beta = self.sample_coefficients(dist.Laplace(loc, scale))
        return {"beta": beta, "sigma": self.sample_sigma()}


class SpikeSlabGuide(_CoefficientGuide):
    """Use normal coefficient coordinates and a Gamma approximation for slab precision."""

    def forward(self, x, y):
        """Return a dictionary of Pyro draws keyed by model site name."""
        concentration = pyro.param("tau_conc", lambda: x.new_tensor(1.), constraint=constraints.positive)
        rate = pyro.param("tau_rate", lambda: x.new_tensor(1.), constraint=constraints.positive)
        tau = pyro.sample("tau", dist.Gamma(concentration, rate))
        loc, scale = self.coefficient_parameters()
        beta = self.sample_coefficients(dist.Normal(loc, scale))
        return {"tau": tau, "beta": beta, "sigma": self.sample_sigma()}

