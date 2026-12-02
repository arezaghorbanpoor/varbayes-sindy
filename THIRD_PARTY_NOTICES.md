# Third-party notices

## PySINDy 2.0.0

VarBayes-Sindy uses PySINDy for the optimizer interface, feature libraries,
differentiation, and sequentially thresholded least squares. The
regularized-horseshoe implementation in `varbayes_sindy/priors.py` closely follows
the structure of `_sample_reg_horseshoe()` and the scale hierarchy in
PySINDy's `SBR` optimizer. The original PySINDy copyright and MIT notice
is reproduced in full and included in wheel and source distributions.

- Release: [PySINDy 2.0.0](https://pypi.org/project/pysindy/2.0.0/)
- Upstream code: [`pysindy/optimizers/sbr.py` at `v2.0.0`](https://github.com/dynamicslab/pysindy/blob/v2.0.0/pysindy/optimizers/sbr.py)
- Upstream license: [`LICENSE` at `v2.0.0`](https://github.com/dynamicslab/pysindy/blob/v2.0.0/LICENSE)
- Distributed notice: [PySINDy-MIT.txt](LICENSES/PySINDy-MIT.txt)

The dependency versions and ranges are listed in [`pyproject.toml`](pyproject.toml).
Those packages are installed separately. The accompanying papers and benchmark
sources are credited in the [research references](docs/references.md).
