"""Delivery time regression model comparison."""

from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, KFold, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DELIVERED_STATUSES = ("Delivered", "Delivered Late")


def train_delivery_model(base: pd.DataFrame, project_dir: Path) -> dict:
    frame = base[
        base["DeliveryTimeMinutes"].notna()
        & base["OrderStatus"].isin(DELIVERED_STATUSES)
    ].copy()
    features = [
        "TrafficScore", "RainImpact", "PeakHour", "WeekendOrder",
        "CustomerTenure", "FinalAmount",
        "Cuisine", "VehicleType", "WeatherCondition", "TrafficLevel",
        "City_restaurant",
    ]
    available = [column for column in features if column in frame.columns]
    X = frame[available].copy()
    y = frame["DeliveryTimeMinutes"].astype(float)
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    X[categorical] = X[categorical].astype("string").fillna("Unknown").astype(object)
    numeric = [column for column in available if column not in categorical]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=42, max_depth=10),
        "RandomForest": RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1, max_depth=14),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    results, fitted = {}, {}
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        results[name] = {
            "MAE": float(mean_absolute_error(y_test, prediction)),
            "MSE": float(mean_squared_error(y_test, prediction)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, prediction))),
            "R2": float(r2_score(y_test, prediction)),
            "CV_RMSE": float(-cross_val_score(
                pipeline, X_train, y_train, cv=cv,
                scoring="neg_root_mean_squared_error", n_jobs=-1,
            ).mean()),
        }
        fitted[name] = pipeline

    top_two = sorted(results, key=lambda name: results[name]["CV_RMSE"])[:2]
    tuning_params = {
        "RandomForest": {
            "model__n_estimators": [80, 120],
            "model__max_depth": [10, 14, None],
            "model__min_samples_leaf": [1, 2],
        },
        "GradientBoosting": {
            "model__n_estimators": [100, 180],
            "model__learning_rate": [0.03, 0.07],
            "model__max_depth": [2, 3],
        },
    }
    for name in top_two:
        if name not in tuning_params:
            continue
        search = RandomizedSearchCV(
            fitted[name],
            tuning_params[name],
            n_iter=4,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        tuned = search.best_estimator_
        prediction = tuned.predict(X_test)
        fitted[name] = tuned
        results[name]["TunedCV_RMSE"] = float(-search.best_score_)
        results[name]["TunedRMSE"] = float(np.sqrt(mean_squared_error(y_test, prediction)))
        results[name]["TunedR2"] = float(r2_score(y_test, prediction))
        results[name]["BestParams"] = search.best_params_

    best_name = min(
        results,
        key=lambda name: results[name].get("TunedCV_RMSE", results[name]["CV_RMSE"]),
    )
    best_model = fitted[best_name]
    prediction = best_model.predict(X_test)
    baseline_prediction = np.full(len(y_test), float(y_train.mean()))
    baseline_metrics = {
        "MAE": float(mean_absolute_error(y_test, baseline_prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, baseline_prediction))),
        "R2": float(r2_score(y_test, baseline_prediction)),
    }
    results["MeanBaseline"] = baseline_metrics
    (project_dir / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, project_dir / "models" / "delivery_time_best_model.pkl")
    reports_dir = project_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "delivery_model_metrics.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame({"Actual": y_test.values, "Predicted": prediction}).to_csv(
        reports_dir / "delivery_predictions.csv", index=False
    )
    residuals = y_test.values - prediction
    plt.figure(figsize=(8, 5))
    plt.scatter(prediction, residuals, alpha=0.25)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted delivery time")
    plt.ylabel("Residual")
    plt.title("Delivery Time Residual Plot")
    plt.tight_layout()
    plt.savefig(project_dir / "images" / "delivery_residuals.png", dpi=150)
    plt.close()
    plt.figure(figsize=(8, 5))
    plt.scatter(y_test.values, prediction, alpha=0.25)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual delivery time")
    plt.ylabel("Predicted delivery time")
    plt.title("Predicted vs Actual Delivery Time")
    plt.tight_layout()
    plt.savefig(project_dir / "images" / "delivery_predicted_vs_actual.png", dpi=150)
    plt.close()

    model_estimator = getattr(best_model.named_steps["model"], "feature_importances_", None)
    if model_estimator is not None:
        names = best_model.named_steps["preprocessor"].get_feature_names_out()
        importance = pd.DataFrame({
            "Feature": names,
            "Importance": model_estimator,
        }).sort_values("Importance", ascending=False).head(20)
        importance.to_csv(reports_dir / "delivery_feature_importance.csv", index=False)
    else:
        importance_path = reports_dir / "delivery_feature_importance.csv"
        if importance_path.exists():
            importance_path.unlink()
    return {
        "results": results,
        "best_model": best_name,
        "selection_metric": "training_cross_validated_RMSE",
        "baseline": baseline_metrics,
        "beats_baseline": baseline_metrics["RMSE"] > results[best_name].get(
            "TunedRMSE", results[best_name]["RMSE"]
        ),
        "test_rows": len(X_test),
    }