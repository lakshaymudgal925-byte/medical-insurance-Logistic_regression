import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from src.config import (ARTIFACT_DIR, OUTPUT_DIR, TARGET, FEATURES,
                        RANDOM_STATE, TEST_SIZE)
from src.data_loader import load_data
from src.preprocessing import build_preprocessor
from src.eda import run_eda
from src.diagnostics import run_diagnostics

def adjusted_r2(r2, n, p):
    """Adjusted R-squared; p is the number of encoded predictors."""
    if n <= p + 1:
        return float("nan")
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

def regression_metrics(y_true, y_pred, p):
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    return {
        "R2": float(r2),
        "Adjusted_R2": float(adjusted_r2(r2, n, p)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }

def make_pipeline(estimator):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", estimator),
    ])

def main():
    df = load_data()
    run_eda(df)

    X = df[FEATURES]
    y = df[TARGET]

    # Split before fitting any transformation: the test set remains unseen.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    ols = make_pipeline(LinearRegression())
    ols.fit(X_train, y_train)

    # Tune alpha using CV on training data only.
    ridge_search = GridSearchCV(
        estimator=make_pipeline(Ridge()),
        param_grid={"regressor__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
        scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    ridge_search.fit(X_train, y_train)
    ridge = ridge_search.best_estimator_

    # Choose by cross-validation RMSE; do not select using test performance.
    best_model = ridge
    best_name = "Ridge Regression"

    models = {"OLS": ols, "Ridge": ridge}
    results = {}
    for name, fitted_model in models.items():
        pred = fitted_model.predict(X_test)
        p = len(fitted_model.named_steps["preprocessor"].get_feature_names_out())
        results[name] = regression_metrics(y_test, pred, p)

    metrics_df = pd.DataFrame(results).T
    metrics_dir = OUTPUT_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_dir / "test_metrics.csv")

    train_pred = ols.predict(X_train)
    # Classical residual-assumption diagnostics are reported for OLS.
    # Ridge is retained as the predictive model selected by CV.
    vif, diagnostic_results = run_diagnostics(
        ols, X_train, y_train, train_pred
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, ARTIFACT_DIR / "best_model.joblib")

    metadata = {
        "model_name": best_name,
        "target": TARGET,
        "features": FEATURES,
        "best_ridge_alpha": float(ridge_search.best_params_["regressor__alpha"]),
        "cv_best_rmse": float(-ridge_search.best_score_),
        "test_metrics": results,
        "diagnostics": diagnostic_results,
        "selection_note": "Ridge selected using training-set cross-validation RMSE.",
        "diagnostics_note": "Residual assumption diagnostics are computed for OLS; VIF uses the shared transformed training predictors.",
    }
    with open(ARTIFACT_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nTest-set metrics:")
    print(metrics_df.round(3))
    print("\nBest Ridge alpha:", ridge_search.best_params_["regressor__alpha"])
    print("\nTop VIF values:")
    print(vif.head(10).round(2).to_string(index=False))
    print(f"\nSaved model and metadata in {ARTIFACT_DIR}")

if __name__ == "__main__":
    main()
