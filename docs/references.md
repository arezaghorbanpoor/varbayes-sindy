# Research references

## Sparse equation discovery and inference

- **Brunton, Proctor, and Kutz (2016).** *Discovering governing equations from data by sparse identification of nonlinear dynamical systems.* The candidate-library formulation and sparse equation discovery provide the foundation for VarBayes-Sindy. [Paper](https://doi.org/10.1073/pnas.1517384113)
- **de Silva et al. (2020).** *PySINDy: A Python package for the sparse identification of nonlinear dynamical systems from data.* VarBayes-Sindy uses PySINDy 2.0.0 for its optimizer interface, feature libraries, differentiation, and STLSQ baseline. PySINDy's `SBR` is the closest software reference for the horseshoe derivative likelihood. [Paper](https://doi.org/10.21105/joss.02104) · [Source at v2.0.0](https://github.com/dynamicslab/pysindy/blob/v2.0.0/pysindy/optimizers/sbr.py)
- **Hirsh, Barajas-Solano, and Kutz (2022).** *Sparsifying priors for Bayesian uncertainty quantification in model discovery.* UQ-SINDy investigates Bayesian sparsity and uncertainty with MCMC and a likelihood on trajectories. This project conditions on a feature matrix and derivative targets. [Paper](https://doi.org/10.1098/rsos.211823)
- **Conti et al. (2026).** *VENI, VINDy, VICI: A generative reduced-order modeling framework with uncertainty quantification.* VINDy provides related work on variational inference for sparse equation discovery. VarBayes-Sindy compares standard and collapsed inference in a fixed-design derivative regression. [Paper](https://doi.org/10.1016/j.neunet.2026.108543)
- **Piironen and Vehtari (2017).** *Sparsity information and regularization in the horseshoe and other shrinkage priors.* Source for the regularized horseshoe prior in `varbayes_sindy/priors.py`. [Paper](https://doi.org/10.1214/17-EJS1337SI)
- **Bingham et al. (2019).** *Pyro: Deep Universal Probabilistic Programming.* VarBayes-Sindy uses Pyro to build the standard-VI model and guide and run stochastic variational inference. [Paper](https://www.jmlr.org/papers/v20/18-403.html) · [Code](https://github.com/pyro-ppl/pyro)
- **Hensman, Rattray, and Lawrence (2012).** *Fast Variational Inference in the Conjugate Exponential Family.* Background on collapsed variational inference. The local collapsed backend uses a conditional Gaussian coefficient block. [Paper](https://arxiv.org/abs/1206.5162)

## Experiment design

- **Wentz and Doostan (2023).** The Duffing experiment uses the parameter set described in *Derivative-based SINDy (DSINDy)*. [Paper](https://doi.org/10.1016/j.cma.2023.116096) · [Benchmark table](https://arxiv.org/html/2211.05918#S5)
- **Naozuka et al. (2022).** The pendulum experiment uses physical parameters and the training initial state from *SINDy-SA framework: enhancing nonlinear system identification with sensitivity analysis*. [Paper](https://doi.org/10.1007/s11071-022-07755-2) · [Pendulum experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC9424817/#Sec8)
- **Messenger and Bortz (2021).** *Weak SINDy: Galerkin-Based Data-Driven Model Selection.* Background for transferring the derivative to a test function in the weak-form calibration example. [Paper](https://doi.org/10.1137/20M1343166)
- **Talts et al. (2018).** *Validating Bayesian Inference Algorithms with Simulation-Based Calibration.* Source for the posterior-rank check in the prior-predictive calibration workflow. [Paper](https://arxiv.org/abs/1804.06788)

The [third-party notices](../THIRD_PARTY_NOTICES.md) describe the software attribution and license text.
