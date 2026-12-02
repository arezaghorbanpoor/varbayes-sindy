# Version 1.0.0

- Package the optimizer, all six original examples, the LV notebook and the benchmark runners. The Python package is `varbayes_sindy` and exports the `VarBayesSindy` optimizer.
- Replace the collapsed precision normal equations with a prior-scaled singular-value solve. Share the conditional and scale density with the Lorenz HMC runner.
- Preserve constant and near-constant features, initialize automatic guides in both coordinate systems and retain initial guesses under scikit-learn cloning.
- Add a projected standard-VI likelihood, precision selection and fixed relative equation residual scales. Use analytic means for the symmetric custom guides and bounded intermediate storage for posterior draws.
- Pin clean and raw benchmark preprocessing. Add public experiment settings and checkpoint callbacks, separate seeds and record training, sampling and propagation times.
- Preserve partial forecasts, record failures and report active and inactive term summaries. Keep reference and approximate intervals separately available.
- Add matched four-method inference, repeated-data calibration, weak-form regression, scaling studies and system-specific physical diagnostics.
- Include the PySINDy license and third-party notices in built distributions.

The experiment guide gives reproduction commands. The verification report links to the numerical results supplied with the release. [Experiments](docs/experiments.md) · [Verification](docs/verification.md)
