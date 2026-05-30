""
Surrogate Model Challenge
=========================

In production we serve a heavy `RandomForestRegressor` (the "teacher") trained
on the scikit-learn Diabetes dataset. To cut latency we want to replace it at
serving time with a lightweight, cross-validated XGBoost **surrogate** that
behaves as much like the forest as possible.

What we care about is **fidelity**: how closely the surrogate's outputs track
the teacher's outputs on held-out data. (This is distinct from how well either
model predicts the ground truth.)

This script trains the teacher, fits and tunes the surrogate via GridSearchCV,
and reports fidelity on the test set.

The problem
-----------
The pipeline runs to completion, but the surrogate's fidelity to the forest
comes out well below where it should be. Get the fidelity above the PASS
threshold the script prints.

Rules:
  - Do NOT change the model types, the dataset, the train/test split, the
    param grid, or PASS_THRESHOLD.
  - Keep RANDOM_STATE = 42.
  - A change that *looks* like an improvement can easily make fidelity worse,
    and one fix on its own may not be enough. Be ready to explain why fidelity
    moves the way it does.

Run:  python surrogate_challenge.py
"""

import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

from xgboost import XGBRegressor

RANDOM_STATE = 42
PASS_THRESHOLD = 0.95

# Use all available training data
TUNING_SAMPLE_FRAC = 1.0


def load_frame():
    """Load diabetes dataset."""
    data = load_diabetes()

    feature_names = list(data.feature_names)

    X = pd.DataFrame(
        data.data,
        columns=feature_names
    )

    y = pd.Series(
        data.target,
        name="target"
    )

    return X, y, feature_names


def fit_teacher(X_train, y_train):

    teacher = RandomForestRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    teacher.fit(X_train.values, y_train.values)

    return teacher


def fit_surrogate(train_df, feature_names, teacher):

    sample = train_df.sample(
        frac=TUNING_SAMPLE_FRAC,
        random_state=RANDOM_STATE
    )

    scaler = StandardScaler()

    X_sample = scaler.fit_transform(
        sample[feature_names]
    )

    ranked = np.array(feature_names)[
        np.argsort(teacher.feature_importances_)
    ]

    print(
        f"Top forest drivers: "
        f"{[str(f) for f in ranked[-3:][::-1]]}"
    )

    target = sample["target"].values

    param_grid = {
        "n_estimators": [300, 600],
        "max_depth": [3, 5],
        "learning_rate": [0.03, 0.05, 0.1],
    }

    base = XGBRegressor(
        objective="reg:squarederror",
        min_child_weight=12,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    search = GridSearchCV(
        estimator=base,
        param_grid=param_grid,
        scoring="r2",
        cv=5,
        n_jobs=-1
    )

    search.fit(
        X_sample,
        target
    )

    print(
        f"Best CV score (R^2): "
        f"{search.best_score_:.4f}"
    )

    print(
        f"Best params: "
        f"{search.best_params_}"
    )
    scaler = StandardScaler()

    X_full = scaler.fit_transform(
        train_df[feature_names]
    )
    surrogate = XGBRegressor(
        objective="reg:squarederror",
        min_child_weight=12,
        random_state=RANDOM_STATE,
        n_jobs=1,
        **search.best_params_
    )

    surrogate.fit(
        X_full,
        train_df["target"].values
    )

    return surrogate, scaler


def evaluate(
    teacher,
    surrogate,
    scaler,
    X_test,
    y_test,
    feature_names
):
    teacher_pred = teacher.predict(
        X_test.values
    )

    X_test_scaled = scaler.transform(
        X_test[feature_names]
    )

    surrogate_pred = surrogate.predict(
        X_test_scaled
    )

    fidelity_r2 = r2_score(
        teacher_pred,
        surrogate_pred
    )

    fidelity_rmse = np.sqrt(
        mean_squared_error(
            teacher_pred,
            surrogate_pred
        )
    )

    teacher_r2 = r2_score(
        y_test.values,
        teacher_pred
    )

    surrogate_r2 = r2_score(
        y_test.values,
        surrogate_pred
    )

    print("\n=== Results (test set) ===")

    print(
        f"Teacher (RF)  R^2 vs ground truth : "
        f"{teacher_r2:.4f}"
    )

    print(
        f"Surrogate     R^2 vs ground truth : "
        f"{surrogate_r2:.4f}"
    )

    print(
        f"Surrogate FIDELITY  R^2 vs teacher : "
        f"{fidelity_r2:.4f}"
    )

    print(
        f"Surrogate FIDELITY RMSE vs teacher : "
        f"{fidelity_rmse:.4f}"
    )

    print("\n=== Verdict ===")

    if fidelity_r2 > PASS_THRESHOLD:
        print(
            f"PASS fidelity {fidelity_r2:.4f} > "
            f"{PASS_THRESHOLD} -- "
            f"surrogate faithfully reproduces the forest."
        )
    else:
        print(
            f"FAIL fidelity {fidelity_r2:.4f} <= "
            f"{PASS_THRESHOLD} -- "
            f"the surrogate is not tracking the forest closely enough."
        )


def main():

    X, y, feature_names = load_frame()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    teacher = fit_teacher(
        X_train,
        y_train
    )

    train_df = X_train.copy()
    train_df["target"] = y_train.values

    surrogate, scaler = fit_surrogate(
        train_df,
        feature_names,
        teacher
    )

    evaluate(
        teacher,
        surrogate,
        scaler,
        X_test,
        y_test,
        feature_names
    )


if __name__ == "__main__":
    main()
