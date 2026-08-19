# -*- coding: utf-8 -*-
"""
Created on Sun Jul 19 22:38:14 2026
Modified to account for a 3% relative error on each fitness evaluation.

@author: joshs
"""

import numpy as np
import pandas as pd
import os
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, Matern
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

os.chdir(Path(__file__).parent)

# =============================================================================
# Noise model
# =============================================================================

RELATIVE_ERROR = 0.03          # 3% relative error on each evaluation
NOISE_FLOOR = 1e-10            # tiny floor to avoid zero-variance points (y=0)


def noise_variance(y_values, rel_err=RELATIVE_ERROR):
    """Per-observation noise variance implied by a fixed relative error."""
    return np.maximum((rel_err * np.abs(y_values)) ** 2, NOISE_FLOOR)


# Define bounds used in original optimisation

bounds = np.array([
    [-60, 0.0],   # x1
    [-60, 0.0],   # x2
    [-60, 0.0],   # x3
    [0.0, 97.3],  # x4
])

N = 4

# =============================================================================
# Load data
# =============================================================================

file = r"C:\Users\joshs\OneDrive - University of Cambridge\Project\PhaseII\MachineLearning\TrainingDataHPC4.csv"

df = pd.read_csv(file)

X = df[["x1", "x2", "x3", "x4"]].values
y = df["fitness"].values

print(df["fitness"].describe())

# =============================================================================
# Scale inputs
# =============================================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =============================================================================
# Candidate kernels
# NOTE: WhiteKernel removed. The noise is now known (3% relative), so it is
# supplied directly via `alpha` rather than left for the GP to estimate as
# a single constant learned from data.
# =============================================================================

kernels = {
    "RBF (very smooth)":        ConstantKernel(1.0) * RBF(length_scale=np.ones(N)),
    "Matern \u03bd=2.5":        ConstantKernel(1.0) * Matern(length_scale=np.ones(N), nu=2.5),
    "Matern \u03bd=1.5":        ConstantKernel(1.0) * Matern(length_scale=np.ones(N), nu=1.5),
    "Matern \u03bd=0.5":        ConstantKernel(1.0) * Matern(length_scale=np.ones(N), nu=0.5),
}

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=1
)


# =============================================================================
# Manual cross-validation (replaces cross_val_predict)
#
# cross_val_predict can't be used directly with a heteroscedastic alpha
# array: alpha must have one entry per TRAINING point, but each fold trains
# on a different-sized/valued subset of the data. This loop:
#   1) splits the fold,
#   2) standardises y using ONLY the training fold (no leakage),
#   3) rescales that fold's noise variance into the same standardised space,
#   4) fits with normalize_y=False (since we're standardising manually),
#   5) un-standardises predictions back to raw fitness units.
# =============================================================================

def manual_cv_predict(kernel, X, y, kf, rel_err=RELATIVE_ERROR, **gp_kwargs):
    preds = np.empty_like(y, dtype=float)

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]

        y_mean, y_std = y_train.mean(), y_train.std()
        y_train_scaled = (y_train - y_mean) / y_std

        alpha_train = noise_variance(y_train, rel_err) / y_std**2

        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha_train,
            normalize_y=False,
            **gp_kwargs
        )
        gp.fit(X_train, y_train_scaled)

        pred_scaled = gp.predict(X_test)
        preds[test_idx] = pred_scaled * y_std + y_mean

    return preds


# =============================================================================
# Train and evaluate
# =============================================================================

best_gp = None
best_scaler = scaler
best_rmse = np.inf
best_kernel_name = None
best_y_mean, best_y_std = None, None

for name, kernel in kernels.items():

    # -------------------------------------------------------------------------
    # Cross-validation performance
    # -------------------------------------------------------------------------

    pred = manual_cv_predict(
        kernel, X_scaled, y, kf,
        n_restarts_optimizer=20,
        random_state=1
    )

    r2 = r2_score(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))

    # -------------------------------------------------------------------------
    # Fit final model using ALL data
    # (standardise y manually, since normalize_y is off)
    # -------------------------------------------------------------------------

    y_mean, y_std = y.mean(), y.std()
    y_scaled = (y - y_mean) / y_std
    alpha_all = noise_variance(y) / y_std**2

    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=alpha_all,
        normalize_y=False,
        n_restarts_optimizer=20,
        random_state=1
    )
    gp.fit(X_scaled, y_scaled)

    # -------------------------------------------------------------------------
    # Best design in the dataset
    # -------------------------------------------------------------------------

    best_idx = np.argmin(y)
    x_best = X_scaled[best_idx].reshape(1, -1)

    mu_best_s, sigma_best_s = gp.predict(x_best, return_std=True)
    mu_best = mu_best_s * y_std + y_mean
    sigma_best = sigma_best_s * y_std   # std scales linearly, no mean shift

    # -------------------------------------------------------------------------
    # Predictive uncertainty across the whole dataset
    # -------------------------------------------------------------------------

    _, sigma_all_s = gp.predict(X_scaled, return_std=True)
    sigma_all = sigma_all_s * y_std

    # -------------------------------------------------------------------------
    # Print results
    # -------------------------------------------------------------------------

    print("=" * 70)
    print(name)
    print("-" * 70)

    print(f"Cross-validation R\u00b2   : {r2:.3f}")
    print(f"Cross-validation RMSE : {rmse:.4f}")

    print("\nOptimised kernel:")
    print(gp.kernel_)

    # Known (not fitted) observation noise, reported in raw fitness units
    mean_noise_std = np.sqrt(noise_variance(y)).mean()
    print(f"\nAssumed noise (3% relative), mean std : {mean_noise_std:.6f}")

    print("\nBest design")
    print(f"Observed fitness  : {y[best_idx]:.4f}")
    print(f"Predicted fitness : {mu_best[0]:.4f}")
    print(f"Prediction std    : {sigma_best[0]:.4f}")

    print("\nPredictive uncertainty over dataset")
    print(f"Mean std : {sigma_all.mean():.4f}")
    print(f"Min std  : {sigma_all.min():.4f}")
    print(f"Max std  : {sigma_all.max():.4f}")

    # -------------------------------------------------------------------------
    # Update best kernel
    # -------------------------------------------------------------------------

    if rmse < best_rmse:
        best_rmse = rmse
        best_gp = gp
        best_kernel_name = name
        best_y_mean, best_y_std = y_mean, y_std

print("=" * 70)

print("\nUsing surrogate:")
print(best_kernel_name)


# =============================================================================
# Find minimum from surrogate model
# =============================================================================

n = 1000000

X_random = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(n, N))
X_random_scaled = scaler.transform(X_random)

# predictions come out in standardised units -> convert back to raw fitness
mu_s, sigma_s = best_gp.predict(X_random_scaled, return_std=True)
mu = mu_s * best_y_std + best_y_mean
sigma = sigma_s * best_y_std

best_pred_idx = np.argmin(mu)

print("\nPredicted optimum:")
print("Predicted fitness =", mu[best_pred_idx])
print("\nVariables:")
print(X_random[best_pred_idx])

best_idx1 = np.argmin(mu)
print(f'fitness = {mu[best_idx1]:.3f} \u00b1 {sigma[best_idx1]:.3f}')

# -------------------------------------------------------------------------
# Random sampling optimisation of fitness and std
# -------------------------------------------------------------------------

beta = 2
acquisition = mu - beta * sigma

best_idx = np.argmin(acquisition)

print("\nSuggested next simulation for potential gain:")
print(X_random[best_idx])
print(f"Predicted = {mu[best_idx]:.3f} \u00b1 {sigma[best_idx]:.3f}")

# -------------------------------------------------------------------------
# Compare with GA result
# -------------------------------------------------------------------------

best_actual = np.min(y)

print("\nCurrent best simulation")
print(best_actual)
print("\nGP predicted optimum")
print(mu[best_idx1])
print("\nImprovement")
print(best_actual - mu[best_idx1])
