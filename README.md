# BayesianML-Research 🧠

### Bayesian Statistics | Probabilistic Machine Learning | Uncertainty Quantification

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/Framework-PyMC-orange" />
  <img src="https://img.shields.io/badge/Domain-Bayesian%20Machine%20Learning-purple" />
  <img src="https://img.shields.io/badge/Focus-Statistical%20Inference-green" />
</p>

---

## About the Project

BayesianML-Research is an independent research workspace exploring Bayesian statistics, probabilistic modelling, and uncertainty quantification in machine learning.

Conventional machine learning approaches often estimate a single set of model parameters. Bayesian machine learning takes a probabilistic approach by representing uncertainty about unknown parameters through probability distributions.

This project explores how prior knowledge and observed data can be combined to estimate posterior distributions and generate probabilistic predictions.

The experiments use **PyMC**, an open-source probabilistic programming framework for Bayesian statistical modelling.

## Research Motivation

Machine learning predictions are not always equally reliable.

Two models may produce similar predictions but have substantially different levels of uncertainty.

Bayesian modelling provides a framework for representing this uncertainty and incorporating prior information into statistical inference.

Potential applications include:

- Healthcare risk estimation.
- Financial forecasting.
- Probabilistic regression.
- Scientific modelling.
- Decision-support systems.
- Uncertainty-aware machine learning.

## Understanding Bayesian Inference

Bayesian inference is based on Bayes' theorem:

\[
P(\theta\mid D)=
\frac{P(D\mid\theta)P(\theta)}{P(D)}
\]

Where:

- \(P(\theta)\): Prior distribution.
- \(P(D\mid\theta)\): Likelihood.
- \(P(\theta\mid D)\): Posterior distribution.
- \(P(D)\): Marginal likelihood or evidence.

The posterior distribution combines prior beliefs with information obtained from observed data.

## Bayesian Modelling Workflow

```mermaid
flowchart TD
    A["Observed Dataset"] --> B["Specify Prior Distributions"]
    B --> C["Define Likelihood"]
    C --> D["Construct Bayesian Model"]
    D --> E["Posterior Sampling using MCMC"]
    E --> F["Posterior Distribution"]
    F --> G["Parameter Estimation"]
    F --> H["Posterior Predictive Distribution"]
    G --> I["Model Evaluation"]
    H --> I
```

## Research Objectives

- Understand Bayesian statistical inference.
- Explore prior and posterior distributions.
- Implement probabilistic regression models.
- Investigate uncertainty in model parameters.
- Generate posterior predictive distributions.
- Evaluate model convergence and sampling diagnostics.
- Compare Bayesian and conventional regression approaches.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyMC | Bayesian modelling and inference |
| ArviZ | Bayesian diagnostics and visualization |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Matplotlib | Statistical visualization |
| Scikit-learn | Conventional ML comparisons |
| Jupyter | Interactive experiments |

## Installation

Clone the repository:

```bash
git clone https://github.com/yash123-vis/BayesianML-Research.git
cd BayesianML-Research
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install pymc arviz numpy pandas matplotlib scikit-learn jupyter
```

Use a Python version supported by the PyMC release you install. Refer to the official installation guide for compatibility information.

## Experiment 1: Bayesian Linear Regression

The first experiment investigates Bayesian linear regression using synthetic data.

The model assumes:

\[
y_i=\alpha+\beta x_i+\epsilon_i
\]

Where:

\[
\epsilon_i\sim\mathcal{N}(0,\sigma^2)
\]

The parameters are assigned prior distributions:

\[
\alpha\sim\mathcal{N}(0,10^2)
\]

\[
\beta\sim\mathcal{N}(0,10^2)
\]

\[
\sigma\sim\operatorname{HalfNormal}(5)
\]

The objective is to estimate the posterior distributions of the intercept, regression coefficient, and observation noise.

### Python Implementation

```python
import numpy as np
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt

# Generate synthetic observations
rng = np.random.default_rng(42)

X = np.linspace(0, 10, 100)
y = 2.5 + 1.7 * X + rng.normal(0, 2, size=100)

# Split observations into training and testing sets
X_train, X_test = X[:80], X[80:]
y_train, y_test = y[:80], y[80:]

# Define the Bayesian regression model
with pm.Model() as model:

    # Specify prior distributions
    alpha = pm.Normal("alpha", mu=0, sigma=10)
    beta = pm.Normal("beta", mu=0, sigma=10)
    sigma = pm.HalfNormal("sigma", sigma=5)

    # Define the likelihood
    mu = alpha + beta * X_train

    y_obs = pm.Normal(
        "y_obs",
        mu=mu,
        sigma=sigma,
        observed=y_train
    )

    # Perform posterior sampling
    idata = pm.sample(
        draws=1000,
        tune=1000,
        chains=4,
        target_accept=0.9,
        random_seed=42
    )

# Summarize posterior distributions
print(
    az.summary(
        idata,
        var_names=["alpha", "beta", "sigma"]
    )
)

# Extract posterior samples
posterior = idata.posterior

alpha_samples = (
    posterior["alpha"].values.reshape(-1)
)

beta_samples = (
    posterior["beta"].values.reshape(-1)
)

sigma_samples = (
    posterior["sigma"].values.reshape(-1)
)

# Generate posterior predictive samples for test observations
mu_samples = (
    alpha_samples[:, None]
    + beta_samples[:, None] * X_test
)

predictive_samples = rng.normal(
    loc=mu_samples,
    scale=sigma_samples[:, None]
)

# Calculate posterior mean prediction
mean_prediction = mu_samples.mean(axis=0)

# Calculate 95% posterior predictive intervals
lower = np.quantile(predictive_samples, 0.025, axis=0)
upper = np.quantile(predictive_samples, 0.975, axis=0)

# Calculate evaluation metrics
coverage = np.mean(
    (y_test >= lower) & (y_test <= upper)
)

mae = np.mean(
    np.abs(y_test - mean_prediction)
)

print("Test MAE:", mae)
print("Predictive Interval Coverage:", coverage)

# Visualize predictions and uncertainty
plt.figure(figsize=(10, 6))

plt.scatter(X_train, y_train, label="Training data")
plt.scatter(X_test, y_test, label="Test data")

plt.plot(
    X_test,
    mean_prediction,
    label="Posterior mean prediction"
)

plt.fill_between(
    X_test,
    lower,
    upper,
    alpha=0.25,
    label="95% posterior predictive interval"
)

plt.xlabel("Input")
plt.ylabel("Target")
plt.title("Bayesian Linear Regression")
plt.legend()
plt.tight_layout()

plt.savefig(
    "bayesian_regression.png",
    dpi=300
)

plt.show()
```

The interval in this example is a **posterior predictive interval**: it includes both parameter uncertainty and observation noise.

## Evaluation and Diagnostics

The experiments will investigate:

| Metric / Diagnostic | Purpose |
|---|---|
| Posterior Mean | Estimate model parameters |
| Credible Interval | Quantify uncertainty about parameters |
| Posterior Predictive Interval | Quantify uncertainty in future observations |
| MAE | Measure prediction error |
| RMSE | Measure squared prediction error |
| R-hat | Assess convergence across chains |
| Effective Sample Size | Evaluate sampling efficiency |
| Divergences | Identify potential sampling problems |

## Planned Research Experiments

**Experiment 1: Bayesian Linear Regression**

Estimate posterior distributions and generate probabilistic predictions.

**Experiment 2: Prior Sensitivity Analysis**

Investigate how different prior distributions affect posterior estimates.

**Experiment 3: Posterior Predictive Checks**

Compare observed data with data generated from the fitted Bayesian model.

**Experiment 4: Bayesian versus Frequentist Regression**

Compare parameter estimates, prediction errors, and uncertainty intervals.

**Experiment 5: Bayesian Classification**

Explore probabilistic classification using Bayesian logistic regression.

**Experiment 6: Uncertainty Analysis**

Investigate how prediction uncertainty changes across different input regions and sample sizes.

Experimental findings will be documented after implementation and validation.

## Repository Structure

```text
BayesianML-Research/
│
├── experiments/
│   ├── bayesian_linear_regression.py
│   ├── prior_sensitivity.py
│   ├── posterior_predictive_checks.py
│   └── bayesian_classification.py
│
├── notebooks/
│   └── bayesian_inference_analysis.ipynb
│
├── results/
│
├── images/
│
├── README.md
└── requirements.txt
```

## References

**PyMC Official Documentation:**

https://www.pymc.io/projects/docs/en/stable/

**PyMC GitHub Repository:**

https://github.com/pymc-devs/pymc

**Research Paper:**

Abril-Pla, O., Andreani, V., Carroll, C., et al. (2023). PyMC: A Modern and Comprehensive Probabilistic Programming Framework in Python. PeerJ Computer Science, 9, e1516.

https://doi.org/10.7717/peerj-cs.1516

## Acknowledgements

This project uses PyMC and ArviZ as open-source dependencies.

The original PyMC framework is maintained by the PyMC development community. This repository is an independent research workspace and does not claim ownership of the underlying libraries.

## Project Status

**Status:** Initial research workspace.

Independent Bayesian experiments, statistical diagnostics, comparative evaluations, and visualizations will be added as they are completed.

---

*Exploring probabilistic machine learning through Bayesian inference and uncertainty quantification.*
