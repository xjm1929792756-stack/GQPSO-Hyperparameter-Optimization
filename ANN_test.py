# ann_test.py
# GQPSO-Optimized ANN / MLPRegressor with Nested Cross-Validation
# Author: Xiaoyu Ma
# Purpose: radionuclide diffusion coefficient prediction / regression task

import warnings
warnings.filterwarnings("ignore")

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from G_QPSO import GQPSO


# =========================
# 1. Basic configuration
# =========================

DATA_PATH = r"D:\WeiXin\WeChat Files\wxid_qtmfkso7mluj22\FileStorage\File\2025-07\数据集.xlsx"
SHEET_NAME = "Sheet1"

OUTER_SPLITS = 5
INNER_SPLITS = 5

RANDOM_STATE = 42

# If the target is a diffusion coefficient, it is usually positive and spans several orders of magnitude.
# Therefore, training on log(y) is more physically reasonable.
USE_LOG_TARGET = True

EPSILON = 1e-12


# =========================
# 2. Load dataset
# =========================

data = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)

X_df = data.iloc[:, :-1]
y_series = data.iloc[:, -1]

X = X_df.values.astype(float)
y = y_series.values.astype(float)

feature_names = list(X_df.columns)

# Handle missing values
# You can also change this to more domain-specific imputation.
X = pd.DataFrame(X, columns=feature_names).fillna(pd.DataFrame(X, columns=feature_names).median()).values
y = pd.Series(y).fillna(pd.Series(y).median()).values

if USE_LOG_TARGET:
    if np.any(y <= 0):
        print("Warning: y contains non-positive values. They will be clipped to EPSILON before log transformation.")
    y_model = np.log(np.maximum(y, EPSILON))
else:
    y_model = y.copy()


# =========================
# 3. ANN hyperparameter decoding
# =========================

"""
GQPSO searches in a continuous space.
ANN hyperparameters include integer and log-scale parameters,
so we need to decode continuous particles into legal ANN parameters.

Search vector:
params[0] -> hidden_layer_1 size
params[1] -> hidden_layer_2 size, 0 means no second hidden layer
params[2] -> log10(alpha)
params[3] -> log10(learning_rate_init)
params[4] -> batch_size
"""

def decode_ann_params(params, n_train_samples):
    h1 = int(round(params[0]))
    h2 = int(round(params[1]))

    h1 = max(4, h1)
    h2 = max(0, h2)

    if h2 < 4:
        hidden_layer_sizes = (h1,)
    else:
        hidden_layer_sizes = (h1, h2)

    alpha = 10 ** params[2]
    learning_rate_init = 10 ** params[3]

    batch_size = int(round(params[4]))
    batch_size = max(4, batch_size)
    batch_size = min(batch_size, n_train_samples)

    return {
        "hidden_layer_sizes": hidden_layer_sizes,
        "alpha": alpha,
        "learning_rate_init": learning_rate_init,
        "batch_size": batch_size
    }


# =========================
# 4. Hyperparameter bounds
# =========================

# hidden1, hidden2, log10(alpha), log10(lr), batch_size
lb = [8,   0,   -6,  -5,  8]
ub = [256, 256, -1,  -2,  64]

D = len(lb)


# =========================
# 5. Metric function
# =========================

def regression_metrics(y_true_raw, y_pred_raw, y_true_log, y_pred_log):
    mse = mean_squared_error(y_true_raw, y_pred_raw)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true_raw, y_pred_raw)
    r2 = r2_score(y_true_raw, y_pred_raw)

    mse_log = mean_squared_error(y_true_log, y_pred_log)
    rmse_log = np.sqrt(mse_log)
    mae_log = mean_absolute_error(y_true_log, y_pred_log)
    r2_log = r2_score(y_true_log, y_pred_log)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "MAE_log": mae_log,
        "MSE_log": mse_log,
        "RMSE_log": rmse_log,
        "R2_log": r2_log
    }


# =========================
# 6. Nested cross-validation
# =========================

outer_kf = KFold(
    n_splits=OUTER_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

all_fold_metrics = []
all_best_params = []
all_histories = []

oof_true = []
oof_pred = []
oof_true_log = []
oof_pred_log = []
oof_index = []

start_all = time.time()

print("=" * 80)
print("GQPSO-ANN Nested Cross-Validation Start")
print("=" * 80)

for outer_fold, (outer_train_index, outer_test_index) in enumerate(outer_kf.split(X), start=1):

    print(f"\nOuter Fold {outer_fold}/{OUTER_SPLITS}")
    print("-" * 80)

    X_outer_train = X[outer_train_index]
    X_outer_test = X[outer_test_index]

    y_outer_train_raw = y[outer_train_index]
    y_outer_test_raw = y[outer_test_index]

    y_outer_train_model = y_model[outer_train_index]
    y_outer_test_model = y_model[outer_test_index]

    inner_kf = KFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE + outer_fold
    )

    # =========================
    # 6.1 Inner objective function
    # =========================

    def ann_objective(raw_params):
        decoded_params = decode_ann_params(raw_params, len(X_outer_train))

        inner_scores = []

        for inner_train_index, inner_val_index in inner_kf.split(X_outer_train):

            X_inner_train = X_outer_train[inner_train_index]
            X_inner_val = X_outer_train[inner_val_index]

            y_inner_train_model = y_outer_train_model[inner_train_index]
            y_inner_val_model = y_outer_train_model[inner_val_index]

            # Fit scalers only on inner training data
            scaler_X = StandardScaler()
            scaler_y = StandardScaler()

            X_inner_train_scaled = scaler_X.fit_transform(X_inner_train)
            X_inner_val_scaled = scaler_X.transform(X_inner_val)

            y_inner_train_scaled = scaler_y.fit_transform(
                y_inner_train_model.reshape(-1, 1)
            ).ravel()

            model = MLPRegressor(
                hidden_layer_sizes=decoded_params["hidden_layer_sizes"],
                activation="relu",
                solver="adam",
                alpha=decoded_params["alpha"],
                learning_rate_init=decoded_params["learning_rate_init"],
                batch_size=decoded_params["batch_size"],
                max_iter=2000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=80,
                random_state=RANDOM_STATE,
                verbose=False
            )

            model.fit(X_inner_train_scaled, y_inner_train_scaled)

            y_inner_pred_scaled = model.predict(X_inner_val_scaled)
            y_inner_pred_model = scaler_y.inverse_transform(
                y_inner_pred_scaled.reshape(-1, 1)
            ).ravel()

            # Since the model target is log(y), RMSE_log is simply RMSE on model target.
            rmse_inner = np.sqrt(
                mean_squared_error(y_inner_val_model, y_inner_pred_model)
            )

            inner_scores.append(rmse_inner)

        return np.mean(inner_scores)

    # =========================
    # 6.2 GQPSO optimization
    # =========================

    print("Running GQPSO for ANN hyperparameter optimization...")

    fold_start = time.time()

    best_params_raw, best_score, history = GQPSO(
        ann_objective,
        D=D,
        nPop=20,
        lb=lb,
        ub=ub,
        maxit=50,
        maxeval=30000
    )

    fold_time = time.time() - fold_start

    best_params_decoded = decode_ann_params(best_params_raw, len(X_outer_train))

    all_best_params.append(best_params_decoded)
    all_histories.append(history)

    print("Best inner RMSE_log:", best_score)
    print("Best ANN parameters:", best_params_decoded)

    # =========================
    # 6.3 Train final model on outer training set
    # =========================

    scaler_X_outer = StandardScaler()
    scaler_y_outer = StandardScaler()

    X_outer_train_scaled = scaler_X_outer.fit_transform(X_outer_train)
    X_outer_test_scaled = scaler_X_outer.transform(X_outer_test)

    y_outer_train_scaled = scaler_y_outer.fit_transform(
        y_outer_train_model.reshape(-1, 1)
    ).ravel()

    final_model = MLPRegressor(
        hidden_layer_sizes=best_params_decoded["hidden_layer_sizes"],
        activation="relu",
        solver="adam",
        alpha=best_params_decoded["alpha"],
        learning_rate_init=best_params_decoded["learning_rate_init"],
        batch_size=best_params_decoded["batch_size"],
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=80,
        random_state=RANDOM_STATE,
        verbose=False
    )

    final_model.fit(X_outer_train_scaled, y_outer_train_scaled)

    # =========================
    # 6.4 Test only on unseen outer test fold
    # =========================

    y_pred_scaled = final_model.predict(X_outer_test_scaled)

    y_pred_model = scaler_y_outer.inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).ravel()

    if USE_LOG_TARGET:
        y_pred_raw = np.exp(y_pred_model)
        y_true_log = y_outer_test_model
        y_pred_log = y_pred_model
    else:
        y_pred_raw = y_pred_model
        y_true_log = np.log(np.maximum(y_outer_test_raw, EPSILON))
        y_pred_log = np.log(np.maximum(y_pred_raw, EPSILON))

    metrics = regression_metrics(
        y_true_raw=y_outer_test_raw,
        y_pred_raw=y_pred_raw,
        y_true_log=y_true_log,
        y_pred_log=y_pred_log
    )

    metrics["Fold"] = outer_fold
    metrics["Best_inner_RMSE_log"] = best_score
    metrics["Runtime_seconds"] = fold_time
    metrics["hidden_layer_sizes"] = str(best_params_decoded["hidden_layer_sizes"])
    metrics["alpha"] = best_params_decoded["alpha"]
    metrics["learning_rate_init"] = best_params_decoded["learning_rate_init"]
    metrics["batch_size"] = best_params_decoded["batch_size"]

    all_fold_metrics.append(metrics)

    oof_index.extend(outer_test_index)
    oof_true.extend(y_outer_test_raw)
    oof_pred.extend(y_pred_raw)
    oof_true_log.extend(y_true_log)
    oof_pred_log.extend(y_pred_log)

    print(f"Fold {outer_fold} results:")
    print(f"  MAE_log  = {metrics['MAE_log']:.6f}")
    print(f"  RMSE_log = {metrics['RMSE_log']:.6f}")
    print(f"  R2_log   = {metrics['R2_log']:.6f}")
    print(f"  MAE      = {metrics['MAE']:.6e}")
    print(f"  RMSE     = {metrics['RMSE']:.6e}")
    print(f"  R2       = {metrics['R2']:.6f}")
    print(f"  Runtime  = {fold_time:.2f} s")


# =========================
# 7. Summarize results
# =========================

total_time = time.time() - start_all

metrics_df = pd.DataFrame(all_fold_metrics)

metric_cols = [
    "MAE", "MSE", "RMSE", "R2",
    "MAE_log", "MSE_log", "RMSE_log", "R2_log",
    "Best_inner_RMSE_log",
    "Runtime_seconds"
]

summary_rows = []

for col in metric_cols:
    summary_rows.append({
        "Metric": col,
        "Mean": metrics_df[col].mean(),
        "Std": metrics_df[col].std(ddof=1)
    })

summary_df = pd.DataFrame(summary_rows)

print("\n" + "=" * 80)
print("Nested CV Mean ± Std Results")
print("=" * 80)

for _, row in summary_df.iterrows():
    print(f"{row['Metric']}: {row['Mean']:.6e} ± {row['Std']:.6e}")

print(f"\nTotal runtime: {total_time:.2f} s")


# =========================
# 8. Out-of-fold full evaluation
# =========================

oof_true = np.array(oof_true)
oof_pred = np.array(oof_pred)
oof_true_log = np.array(oof_true_log)
oof_pred_log = np.array(oof_pred_log)
oof_index = np.array(oof_index)

oof_metrics = regression_metrics(
    y_true_raw=oof_true,
    y_pred_raw=oof_pred,
    y_true_log=oof_true_log,
    y_pred_log=oof_pred_log
)

print("\n" + "=" * 80)
print("Out-of-Fold Overall Evaluation")
print("=" * 80)

for key, value in oof_metrics.items():
    print(f"{key}: {value:.6e}")


# =========================
# 9. Save results
# =========================

metrics_df.to_csv("ANN_GQPSO_nested_cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
summary_df.to_csv("ANN_GQPSO_nested_cv_summary.csv", index=False, encoding="utf-8-sig")

oof_df = pd.DataFrame({
    "sample_index": oof_index,
    "y_true": oof_true,
    "y_pred": oof_pred,
    "log_y_true": oof_true_log,
    "log_y_pred": oof_pred_log
}).sort_values("sample_index")

oof_df.to_csv("ANN_GQPSO_oof_predictions.csv", index=False, encoding="utf-8-sig")

print("\nFiles saved:")
print("  ANN_GQPSO_nested_cv_fold_metrics.csv")
print("  ANN_GQPSO_nested_cv_summary.csv")
print("  ANN_GQPSO_oof_predictions.csv")


# =========================
# 10. Plot prediction scatter
# =========================

plt.figure(figsize=(7, 6))
plt.scatter(oof_true, oof_pred, alpha=0.7)

min_val = min(np.min(oof_true), np.min(oof_pred))
max_val = max(np.max(oof_true), np.max(oof_pred))

plt.plot([min_val, max_val], [min_val, max_val], "r--")
plt.xlabel("True value")
plt.ylabel("Predicted value")
plt.title("GQPSO-ANN: Out-of-Fold Prediction")
plt.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("ANN_GQPSO_prediction_scatter_raw.png", dpi=300)
plt.show()


plt.figure(figsize=(7, 6))
plt.scatter(oof_true_log, oof_pred_log, alpha=0.7)

min_log = min(np.min(oof_true_log), np.min(oof_pred_log))
max_log = max(np.max(oof_true_log), np.max(oof_pred_log))

plt.plot([min_log, max_log], [min_log, max_log], "r--")
plt.xlabel("True log value")
plt.ylabel("Predicted log value")
plt.title("GQPSO-ANN: Out-of-Fold Log-scale Prediction")
plt.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("ANN_GQPSO_prediction_scatter_log.png", dpi=300)
plt.show()


# =========================
# 11. Plot convergence curves
# =========================

plt.figure(figsize=(8, 6))

for i, hist in enumerate(all_histories, start=1):
    if hist is not None and len(hist) > 0:
        plt.semilogy(hist[:, 0], hist[:, 1], label=f"Fold {i}")

plt.xlabel("Function evaluations")
plt.ylabel("Best objective value")
plt.title("GQPSO-ANN Convergence Curves")
plt.grid(True, linestyle="--", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("ANN_GQPSO_convergence_curves.png", dpi=300)
plt.show()