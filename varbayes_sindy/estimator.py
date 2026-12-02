"""Sparse Bayesian regression for derivative data with PySINDy.

Standard variational inference (VI) fits Pyro guides directly. Collapsed
VI marginalizes the coefficients while fitting the residual and shrinkage
scales. Both backends return a sparse equation and joint coefficient draws.
"""

from copy import deepcopy
from time import perf_counter
import warnings
import numpy as np
import torch
import pyro
import pyro.distributions as dist
from pyro.distributions.transforms import LowerCholeskyAffine
from pyro.infer.autoguide.initialization import init_to_value
from pysindy.optimizers import BaseOptimizer
from varbayes_sindy.collapsed_vi import CollapsedVI
from varbayes_sindy.priors import HorseshoePrior, StudentTPrior, LaplacePrior, SpikeSlabPrior
from varbayes_sindy.guides import HorseshoeGuide, StudentTGuide, LaplaceGuide, SpikeSlabGuide, make_autoguide
from varbayes_sindy.numerics import scale_feature_columns, summarize_coefficients

class VarBayesSindy(BaseOptimizer):
    """Sparse Bayesian regression for derivative observations.

    Parameters
    ----------
    noise_hyper_lambda : float, default=1.
        Rate of the unit-shape Gamma prior on the positive excess residual
        standard deviation.
    num_steps, warm_steps : int, default=2000
        Update counts for the custom or collapsed fit and the automatic guide stage,
        respectively.
    learning_rate_warm : float, default=0.01
        Initial Adam learning rate for the automatic guide.
    learning_rate : float, default=0.001
        Initial Adam learning rate for the custom guide or collapsed fit.
    threshold : float, default=0.1
        Minimum magnitude for retaining a posterior mean coefficient, in
        physical coefficient units.
    guide_type : str, default="AutoNormal"
        Automatic guide used in the warm stage. Supported names are
        ``AutoNormal``, ``AutoDelta``, ``AutoMultivariateNormal``, and
        ``AutoLowRankMultivariateNormal``.
    custom_guide : str, default="StudentTGuide"
        Custom guide. Its family must match ``prior_type`` when this stage runs.
    prior_type : str, default="StudentTPrior"
        Coefficient prior. Supported names are ``StudentTPrior``,
        ``LaplacePrior``, ``HorseshoePrior``, and ``SpikeSlabPrior``.
    normalize_data : bool, default=True
        Divide varying feature columns by their population standard deviation
        without centering. Constant and numerically near-constant columns
        use a factor of one.
    warm_up, continue_after_warm : bool, default=True
        Enable the automatic and custom guide stages, respectively, in
        standard VI. Enable at least one stage for that backend. With both enabled, the automatic guide's
        coefficient median initializes the custom guide.
    prior_kwargs, guide_kwargs : dict or None, optional
        Arguments for the prior and the automatic guide, respectively.
    vi_kwargs : dict or None, optional
        Training and sampling settings. Supported keys are ``num_samples``
        (default 1000), ``num_particles`` (default 1), ``lr_decay`` (default
        1.), ``verbose`` (default False), and ``progress_every`` (default 0).
        A positive ``progress_every`` reports the negative ELBO every n
        steps and at the end of each stage, taking precedence over
        ``verbose``. With no interval, ``verbose`` uses the parameter
        snapshot schedule.
    custom_guide_kwargs : dict or None, optional
        Supports ``init_scale``, the positive starting scale for the custom
        guide (default 0.02).
    unbias : bool, default=False
        Refit the selected terms by least squares for the point estimate.
    random_state : int or None, default=0
        Seed for the local random number generator during fitting.
    sigma_floor : float, default=0.
        Nonnegative offset added to the sampled derivative residual standard
        deviation in the likelihood.
    whiten_features : bool, default=False
        Use an invertible QR coefficient reparameterization. Requires a
        full-column-rank feature matrix.
    scale_qr_by_targets : bool, default=False
        Divide the QR coefficient coordinates by the RMS of the training
        derivatives, with a minimum divisor of one. Requires
        ``whiten_features=True``.
    collapsed_vi : bool, default=False
        Fit the scale distributions with the coefficients integrated out.
        Supports Horseshoe, Student-t, and Laplace priors. It uses a
        lognormal guide for the scales and the exact conditional Gaussian
        for the coefficients. The standard guide, warm-up, coefficient
        initialization, and QR coordinate settings apply to standard VI.
        Collapsed VI uses an internal QR factorization and the same feature
        normalization.
    precision : {"float32", "float64"}, default="float32"
        Standard VI tensor dtype. Collapsed inference uses float64.
    projected_likelihood : bool, default=True
        Use the QR-projected Gaussian likelihood for tall designs in
        standard VI. Retain the residual orthogonal to the design space.
    residual_scales : sequence of float or None
        Fixed relative derivative standard deviations, one per equation.
        The effective global SD multiplies each entry. The default uses ones.
    training_callback : callable or None
        Called as callback(optimizer, stage, completed_step) after each Pyro
        update while that fit's parameter store is active.
    initial_guess : array-like or None
        Initial coefficients in physical units. None uses zero locations.
    max_iter, normalize_columns, copy_X : parent estimator parameters
        VI uses the stage-specific budgets above. Set ``normalize_data``
        for feature scaling. The parent ``normalize_columns`` must be False.

    Attributes
    ----------
    coef_, sparse_coef_, posterior_mean_coef_ : ndarray
        Coefficients with shape (n_targets, n_features), in physical units.
        ``coef_`` is the point estimate used for prediction, ``sparse_coef_``
        contains the thresholded means, and ``posterior_mean_coef_`` contains
        the raw means.
    support_ : ndarray of bool
        Terms retained by thresholding the raw means.
    debiased_coef_ : ndarray or None
        Refitted point estimate when ``unbias=True``.
    beta_samples : ndarray, shape (n_draws, n_targets, n_features)
        Joint, unthresholded draws in physical coefficient units.
    sigma_samples : ndarray, shape (n_draws,)
        Effective common derivative SD draws, including ``sigma_floor``.
    equation_sigma_samples_ : ndarray, shape (n_draws, n_targets)
        Common SD draws multiplied by the fixed equation-relative scales.
    losses_warm_, losses_ : ndarray
        Negative ELBO history for the automatic and custom or collapsed stages.
    param_history_warm_, param_history_ : dict
        Periodic snapshots of guide parameters for each stage.
    fitted_guide_ : str
        Guide name recorded in diagnostics, including ``CollapsedVI``.
    posterior_is_point_mass_ : bool
        True for a fit that uses only ``AutoDelta``.

    Notes
    -----
    The QR map includes its Jacobian in the prior density. Posterior
    coefficient draws are mapped back to physical units before thresholding
    or trajectory integration. Collapsed VI averages the conditional
    coefficient means to obtain its point estimate. Parameter store state
    is scoped to each standard VI fit.

    Examples
    --------
    Fit a one-term derivative regression from an explicit zero start.

    >>> x = np.linspace(-1., 1., 20)[:, None]
    >>> optimizer = VarBayesSindy(warm_up=False, num_steps=3,
    ...                    sigma_floor=.01, initial_guess=np.zeros((1, 1)),
    ...                    vi_kwargs={"num_samples": 8})
    >>> _ = optimizer.fit(x, -x)
    >>> optimizer.beta_samples.shape
    (8, 1, 1)
    """

    def __init__(self, noise_hyper_lambda=1., num_steps=2000, warm_steps=2000,
                 learning_rate_warm=.01, learning_rate=.001, threshold=.1,
                 guide_type="AutoNormal", custom_guide="StudentTGuide",
                 prior_type="StudentTPrior", normalize_data=True, warm_up=True,
                 continue_after_warm=True, prior_kwargs=None, vi_kwargs=None,
                 guide_kwargs=None, custom_guide_kwargs=None, unbias=False,
                 random_state=0, sigma_floor=0., whiten_features=False,
                 scale_qr_by_targets=False, collapsed_vi=False, initial_guess=None,
                 max_iter=20, normalize_columns=False, copy_X=True, training_callback=None,
                 precision="float32", projected_likelihood=True, residual_scales=None):
        super().__init__(unbias=unbias, max_iter=max_iter, normalize_columns=normalize_columns,
                         copy_X=copy_X, initial_guess=None)
        self.initial_guess = initial_guess
        self.training_callback = training_callback
        self.residual_scales = residual_scales
        self.precision = precision
        self.projected_likelihood = projected_likelihood
        self.noise_hyper_lambda = noise_hyper_lambda
        self.num_steps = num_steps
        self.warm_steps = warm_steps
        self.learning_rate_warm = learning_rate_warm
        self.learning_rate = learning_rate
        self.threshold = threshold
        self.guide_type = guide_type
        self.custom_guide = custom_guide
        self.prior_type = prior_type
        self.normalize_data = normalize_data
        self.warm_up = warm_up
        self.continue_after_warm = continue_after_warm
        self.prior_kwargs = prior_kwargs
        self.vi_kwargs = vi_kwargs
        self.guide_kwargs = guide_kwargs
        self.custom_guide_kwargs = custom_guide_kwargs
        self.random_state = random_state
        self.sigma_floor = sigma_floor
        self.whiten_features = whiten_features
        self.scale_qr_by_targets = scale_qr_by_targets
        self.collapsed_vi = collapsed_vi

    def set_params(self, **params):
        """Set estimator parameters and support sklearn pipeline chaining."""
        super().set_params(**params)
        return self

    def _validate(self):
        """Check configuration constraints before either inference backend runs."""
        if not isinstance(self.collapsed_vi, (bool, np.bool_)):
            raise ValueError("collapsed_vi must be a boolean")
        if self.precision not in ("float32", "float64"):
            raise ValueError("precision must be float32 or float64")
        if self.normalize_columns:
            raise ValueError("Use normalize_data; parent normalize_columns is unsupported")
        if self.scale_qr_by_targets and not self.whiten_features:
            raise ValueError("scale_qr_by_targets requires whiten_features")
        for name in ("noise_hyper_lambda", "learning_rate", "learning_rate_warm"):
            if not np.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                raise ValueError(name + " must be finite and positive")
        if not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if not np.isfinite(self.sigma_floor) or self.sigma_floor < 0:
            raise ValueError("sigma_floor must be finite and nonnegative")
        if not (self.collapsed_vi or self.warm_up or self.continue_after_warm):
            raise ValueError("At least one inference stage must run")
        stages = (("warm_steps", self.warm_up and not self.collapsed_vi),
                  ("num_steps", self.collapsed_vi or self.continue_after_warm))
        for name, enabled in stages:
            if enabled and (not isinstance(getattr(self,name),int) or getattr(self,name)<1):
                raise ValueError(name + " must be a positive integer")
        opts = self.vi_kwargs or {}
        if set(opts) - {"num_samples", "verbose", "num_particles", "lr_decay", "progress_every"}:
            raise ValueError("Unknown vi_kwargs option")
        progress_every = opts.get("progress_every", 0)
        if isinstance(progress_every, bool) or not isinstance(progress_every, int) or progress_every < 0:
            raise ValueError("progress_every must be a nonnegative integer")
        lr_decay = opts.get("lr_decay", 1.)
        if not np.isfinite(lr_decay) or not 0 < lr_decay <= 1:
            raise ValueError("lr_decay must be in (0, 1]")
        for name, default in (("num_samples",1000),("num_particles",1)):
            value=opts.get(name,default)
            if not isinstance(value,int) or value<1:
                raise ValueError(name + " must be a positive integer")
        self._key = self.prior_type.lower().removesuffix("prior")
        if self._key not in {"horseshoe", "studentt", "laplace", "spikeslab"}:
            raise ValueError("Unknown prior_type")
        if self.collapsed_vi:
            if self._key == "spikeslab":
                raise ValueError("collapsed_vi supports HorseshoePrior, StudentTPrior, and LaplacePrior")
            return
        guide_options = self.custom_guide_kwargs or {}
        if set(guide_options) - {"init_scale"}:
            raise ValueError("custom_guide_kwargs supports only init_scale")
        init_scale = guide_options.get("init_scale", .02)
        if not np.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("Custom guide init_scale must be finite and positive")
        if self.continue_after_warm and self.custom_guide.lower().removesuffix("guide") != self._key:
            raise ValueError("Select the matching custom guide for this prior")

    def fit(self, x, y, sample_weight=None, **kwargs):
        """Fit the configured variational guide to derivative data.

        Parameters
        ----------
        x : array-like, shape (n_samples, n_features)
            Library matrix evaluated at the training states.
        y : array-like, shape (n_samples,) or (n_samples, n_targets)
            Observed or estimated derivatives in physical units.
        sample_weight : None, optional
            Reserved for compatibility with the PySINDy optimizer interface.
        **kwargs
            Arguments forwarded to the base optimizer's ``fit``.

        Returns
        -------
        self : VarBayesSindy
            Fitted optimizer.

        Raises
        ------
        ValueError
            If the configuration is invalid or sample weights are supplied.
        """
        self._validate()
        if sample_weight is not None:
            raise ValueError("Weighted likelihoods are not implemented")
        initial_guess = self.initial_guess
        if np.ndim(x) == 2 and np.ndim(y) in (1, 2):
            n_targets = 1 if np.ndim(y) == 1 else np.shape(y)[1]
            if self.collapsed_vi or initial_guess is None:
                self.initial_guess = np.zeros((n_targets, np.shape(x)[1]))
            else:
                self.initial_guess = np.atleast_2d(initial_guess)
        try:
            result = super().fit(x, np.asarray(y), **kwargs)
        finally:
            self.initial_guess = initial_guess
        self.debiased_coef_ = self.coef_.copy() if self.unbias else None
        return result

    def _pyro_model(self, x, y):
        """Define the coefficient prior and Gaussian derivative likelihood."""
        transform = self._coefficient_transform
        beta = self.prior_(coefficient_transform=transform)
        if transform is not None:
            beta = transform.inv(beta)
        mu = x @ beta.transpose(-1, -2)
        sigma = pyro.sample("sigma", dist.Gamma(x.new_tensor(1.), x.new_tensor(self.noise_hyper_lambda)))
        scale = sigma + self.sigma_floor
        relative = getattr(self, "residual_scales_", None)
        scales = scale if relative is None else scale * x.new_tensor(relative)
        if getattr(self, "_projected_rows_", 0):
            orthogonal = self._projected_rows_ * y.shape[1]
            pyro.factor("orthogonal_obs", -self._orthogonal_sse_ / (2 * scale**2)
                        - orthogonal * (scale.log() + .5 * np.log(2 * np.pi))
                        - self._projected_rows_ * np.log(self.residual_scales_).sum())
        with pyro.plate("data", len(y)):
            pyro.sample("obs", dist.Normal(mu, scales).to_event(1), obs=y)

    def _train(self, guide, x, y, steps, lr, *, stage):
        """Run SVI and retain the loss trace and periodic parameter snapshots."""
        opts = self.vi_kwargs or {}
        progress_every = opts.get("progress_every", 0)
        enumerate_spike = self._key == "spikeslab" and self._coefficient_transform is None
        cls = pyro.infer.TraceEnum_ELBO if enumerate_spike else pyro.infer.Trace_ELBO
        loss = cls(max_plate_nesting=2, num_particles=opts.get("num_particles", 1))
        optim = pyro.optim.ClippedAdam({"lr": lr, "lrd": opts.get("lr_decay", 1.)})
        svi = pyro.infer.SVI(self._pyro_model, guide, optim, loss)
        losses, history = [], {}
        for step in range(steps):
            value = svi.step(x, y)
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite ELBO at step {step}")
            losses.append(value)
            if step % 100 == 0 or step == steps - 1:
                for name, param in pyro.get_param_store().items():
                    history.setdefault(name, []).append(param.detach().cpu().numpy().copy())
                if not progress_every and opts.get("verbose", False):
                    print(f"Step {step}, negative ELBO {value:.6g}")
            completed = step + 1
            if self.training_callback is not None:
                self.training_callback(self, stage, completed)
            if progress_every and (completed % progress_every == 0 or completed == steps):
                print(f"SVI ({stage} guide) {completed}/{steps} steps, negative ELBO {value:.6g}",
                      flush=True)
        return np.asarray(losses), history

    def _draw_posterior(self, guide, x, y, count):
        """Draw coefficients and effective residual scales in physical units."""
        # Draw sequentially so each guide controls the shape of its latent sites.
        with torch.no_grad():
            beta = np.empty((count, y.shape[1], x.shape[1]))
            sigma = np.empty(count)
            for index in range(count):
                draw = guide(x, y)
                value = draw["beta"]
                if self._coefficient_transform is not None:
                    value = self._coefficient_transform.inv(value)
                beta[index] = value.cpu().numpy() / self.scale_
                sigma[index] = draw["sigma"].item() + self.sigma_floor
        return {"beta": beta, "sigma": sigma}

    @staticmethod
    def _qr_coefficient_transform(x, target_scale=1., dtype=torch.float32):
        """Build the lower-triangular QR map in the library's column order."""
        n_features = x.shape[1]
        # Reverse columns so QR yields a lower triangular map in the original order.
        _, upper = np.linalg.qr(x[:, ::-1] / np.sqrt(len(x)), mode="reduced")
        if np.linalg.matrix_rank(upper) != n_features:
            raise ValueError("whiten_features requires a full-rank feature matrix")
        upper *= np.where(upper.diagonal() < 0, -1., 1.)[:, None]
        lower = torch.tensor(upper[::-1, ::-1].copy() / target_scale, dtype=dtype)
        return LowerCholeskyAffine(lower.new_zeros(n_features), lower)

    def _automatic_guide(self, initial_beta):
        """Initialize the automatic guide in the optimizer's coefficient coordinates."""
        options = dict(self.guide_kwargs or {})
        options.setdefault("init_loc_fn", init_to_value(values={
            "beta": initial_beta,
            "sigma": initial_beta.new_tensor(1.),
        }))
        return make_autoguide(self._pyro_model, self.guide_type, options)

    def _fit_collapsed(self, normalized, y, prior_class):
        """Train the scale-only backend and reconstruct the coefficient posterior."""
        self.prior_ = prior_class(y.shape[1], normalized.shape[1], **(self.prior_kwargs or {}))
        self._coefficient_transform = None
        backend = CollapsedVI(normalized, y, self.scale_, self.prior_, self.sigma_floor,
                              self.noise_hyper_lambda, self.residual_scales_)
        rng = np.random.default_rng(self.random_state)
        options = self.vi_kwargs or {}
        started = perf_counter()
        self.losses_, self.param_history_ = backend.fit(self.num_steps, self.learning_rate, options, rng)
        self.training_seconds_ = perf_counter() - started
        started = perf_counter()
        draws, means = backend.sample(options.get("num_samples", 1000), rng)
        self.sampling_seconds_ = perf_counter() - started
        self._collapsed_fit_ = backend
        self.guide = backend
        self.posterior_is_point_mass_ = False
        self.fitted_guide_ = "CollapsedVI"
        self._store_posterior(draws, means)

    def _reduce(self, x, y):
        """Scale the design and dispatch the fit from PySINDy's optimizer interface."""
        normalized, self.scale_ = scale_feature_columns(x, self.normalize_data)
        self.residual_scales_ = (np.ones(y.shape[1]) if self.residual_scales is None
                                 else np.asarray(self.residual_scales, dtype=float))
        if (self.residual_scales_.shape != (y.shape[1],) or (self.residual_scales_ <= 0).any()
                or not np.isfinite(self.residual_scales_).all()):
            raise ValueError("residual_scales must contain a positive finite multiplier per equation")
        self.mean_ = np.zeros(x.shape[1])
        singular = np.linalg.svd(normalized, compute_uv=False)
        rank = int(np.sum(singular > max(x.shape) * np.finfo(float).eps * singular[0]))
        self.design_rank_ = rank
        self.design_condition_ = (float(singular[0] / singular[-1]) if rank == x.shape[1] else None)
        if self.sigma_floor == 0 and len(y) > rank:
            basis, _, _ = np.linalg.svd(normalized, full_matrices=False)
            error = np.linalg.norm(y - basis[:, :rank] @ (basis[:, :rank].T @ y))
            if error <= 16 * max(x.shape) * np.finfo(float).eps * max(1., np.linalg.norm(y)):
                warnings.warn("Exact interpolation with zero sigma_floor can yield an improper posterior. "
                              "Set a positive floor in derivative units.", RuntimeWarning, stacklevel=2)
        priors = dict(
            horseshoe=HorseshoePrior, studentt=StudentTPrior,
            laplace=LaplacePrior, spikeslab=SpikeSlabPrior,
        )
        self.losses_warm_, self.losses_ = np.array([]), np.array([])
        self.param_history_warm_, self.param_history_ = {}, {}
        self._collapsed_fit_ = None
        if self.collapsed_vi:
            self._fit_collapsed(normalized, y, priors[self._key])
            return

        target_scale = 1.
        if self.scale_qr_by_targets:
            # Use one derivative RMS to set the scale of the QR coordinates.
            target_scale = max(1., np.sqrt(np.mean(np.square(y, dtype=float))))
        dtype = getattr(torch, self.precision)
        self._coefficient_transform = (
            self._qr_coefficient_transform(normalized, target_scale, dtype) if self.whiten_features else None
        )
        self._projected_rows_ = 0
        if self.projected_likelihood and len(y) > normalized.shape[1]:
            basis, upper = np.linalg.qr(normalized, mode="reduced")
            projected = basis.T @ y
            self._orthogonal_sse_ = float(np.square((y - basis @ projected) / self.residual_scales_).sum())
            self._projected_rows_ = len(y) - len(projected)
            xt, yt = torch.as_tensor(upper, dtype=dtype), torch.as_tensor(projected, dtype=dtype)
        else:
            xt, yt = torch.as_tensor(normalized, dtype=dtype), torch.as_tensor(y, dtype=dtype)
        self._fit_x_, self._fit_y_ = xt, yt
        initial_beta = xt.new_zeros((y.shape[1], x.shape[1]))
        if self.initial_guess is not None:
            initial_beta = torch.as_tensor(self.initial_guess * self.scale_, dtype=xt.dtype)
        if self._coefficient_transform is not None:
            initial_beta = self._coefficient_transform(initial_beta)
        guides = dict(
            horseshoe=HorseshoeGuide, studentt=StudentTGuide,
            laplace=LaplaceGuide, spikeslab=SpikeSlabGuide,
        )
        # Isolate this fit from the caller's Pyro parameter store and Torch RNG.
        with pyro.get_param_store().scope() as state, torch.random.fork_rng(devices=[]):
            if self.random_state is not None:
                torch.manual_seed(self.random_state)
            self.prior_ = priors[self._key](y.shape[1], x.shape[1], **(self.prior_kwargs or {}))
            started = perf_counter()
            if self.warm_up:
                self.guide = self._automatic_guide(initial_beta)
                self.losses_warm_, self.param_history_warm_ = self._train(
                    self.guide, xt, yt, self.warm_steps, self.learning_rate_warm, stage="automatic",
                )
                if self.continue_after_warm:
                    initial_beta = self.guide.median(xt, yt)["beta"].detach().clone()
            if self.continue_after_warm:
                pyro.clear_param_store()
                self.guide = guides[self._key](
                    y.shape[1], x.shape[1], init_loc=initial_beta,
                    matrix_event=self._coefficient_transform is not None,
                    **(self.custom_guide_kwargs or {}),
                )
                self.losses_, self.param_history_ = self._train(
                    self.guide, xt, yt, self.num_steps, self.learning_rate, stage="custom",
                )
            self.posterior_is_point_mass_ = bool(
                self.warm_up and not self.continue_after_warm and self.guide_type == "AutoDelta"
            )
            if self.posterior_is_point_mass_:
                warnings.warn("AutoDelta is a point estimate, not an uncertainty distribution")
            count = (self.vi_kwargs or {}).get("num_samples", 1000)
            self.training_seconds_ = perf_counter() - started
            started = perf_counter()
            draws = self._draw_posterior(self.guide, xt, yt, count)
            self.sampling_seconds_ = perf_counter() - started
            means = draws["beta"]
            if self.continue_after_warm:
                location = pyro.param("beta_loc").detach()
                if self._coefficient_transform is not None:
                    location = self._coefficient_transform.inv(location)
                means = (location.numpy() / self.scale_)[None]
        self.param_state_ = deepcopy(state)
        self.fitted_guide_ = self.custom_guide if self.continue_after_warm else self.guide_type
        self._store_posterior(draws, means)

    def _store_posterior(self, draws, mean_samples):
        """Store raw draws and select terms using the posterior means."""
        self.beta_samples = draws["beta"]
        self.sigma_samples = draws["sigma"]
        self.equation_sigma_samples_ = self.sigma_samples[:, None] * self.residual_scales_
        self.posterior_mean_coef_, self.sparse_coef_, self.support_ = summarize_coefficients(
            mean_samples, self.threshold,
        )
        self.coef_ = self.sparse_coef_.copy()
        self.history_ = [self.posterior_mean_coef_.copy(), self.sparse_coef_.copy()]

    def sample_posterior(self, num_samples=1000, random_state=0):
        """Draw from the fitted variational posterior.

        Parameters
        ----------
        num_samples : int, default=1000
            Positive number of joint draws.
        random_state : int or None, default=0
            Seed for local posterior sampling. ``None`` leaves draws unseeded
            in collapsed VI and uses the current PyTorch state in standard VI.

        Returns
        -------
        draws : dict
            ``beta`` contains raw coefficient draws with shape
            (num_samples, n_targets, n_features). ``sigma`` contains effective
            derivative residual standard deviations with shape (num_samples,).

        Raises
        ------
        RuntimeError
            If the optimizer has yet to be fitted.
        ValueError
            If the sample count is invalid.
        """
        collapsed_fit = getattr(self, "_collapsed_fit_", None)
        if collapsed_fit is None and not hasattr(self, "param_state_"):
            raise RuntimeError("Fit before sampling")
        if not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if collapsed_fit is not None:
            draws, _ = collapsed_fit.sample(num_samples, np.random.default_rng(random_state))
            return draws
        with pyro.get_param_store().scope(deepcopy(self.param_state_)), torch.random.fork_rng(devices=[]):
            if random_state is not None:
                torch.manual_seed(random_state)
            return self._draw_posterior(self.guide, self._fit_x_, self._fit_y_, num_samples)
