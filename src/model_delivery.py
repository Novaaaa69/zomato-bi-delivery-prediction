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
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


DELIVERED_STATUSES = ("Delivered", "Delivered Late")
DELIVERY_FEATURES = (
    "FoodCost", "DeliveryFee", "Discount", "AverageCost",
    "PeakHour", "WeekendOrder", "OrderHour", "DayOfWeek",
    "Cuisine", "City_restaurant",
)
POST_OUTCOME_FEATURES = {
    "OrderStatus", "DeliveryTimeMinutes", "DeliveryTimeRawMinutes",
    "DeliveryTimeExtremeOutlier", "CustomerRating", "DeliveryRating",
    "FoodRating", "AverageRating", "OrderItemCostAbsDifference",
    "OrderItemTotal", "RestaurantRevenue", "RestaurantOrderCount",
    "RestaurantPopularity", "AverageBasketValue", "CustomerLifetimeValue",
    "OrderFrequency", "DeliveryEfficiency", "AverageDeliveryTime",
    "Rating_partner", "VehicleType",
}


def _chronological_train_test_split(
    frame: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    dated = frame.copy()
    dated["OrderDate"] = pd.to_datetime(dated["OrderDate"], errors="coerce")
    if dated["OrderDate"].isna().any():
        raise ValueError("OrderDate must be present and parseable for every delivery row")
    unique_dates = pd.Index(dated["OrderDate"].dt.normalize().sort_values().unique())
    if len(unique_dates) < 2:
        raise ValueError("At least two distinct order dates are required for a chronological split")
    cutoff_index = min(max(int(len(unique_dates) * (1 - test_fraction)), 1), len(unique_dates) - 1)
    test_start = pd.Timestamp(unique_dates[cutoff_index])
    dated = dated.sort_values(["OrderDate", "OrderTime", "OrderID"], kind="mergesort")
    train = dated[dated["OrderDate"].dt.normalize() < test_start]
    test = dated[dated["OrderDate"].dt.normalize() >= test_start]
    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty train or test set")
    return train, test, test_start


def _date_grouped_time_splits(
    frame: pd.DataFrame, n_splits: int = 3
) -> list[tuple[np.ndarray, np.ndarray]]:
    order_dates = pd.to_datetime(frame["OrderDate"], errors="coerce")
    if order_dates.isna().any():
        raise ValueError("OrderDate must be present and parseable for every delivery row")
    normalized_dates = order_dates.dt.normalize()
    unique_dates = pd.Index(normalized_dates.unique()).sort_values()
    if len(unique_dates) <= n_splits:
        raise ValueError("Not enough distinct dates for date-grouped time-series validation")
    splitter = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for train_date_positions, test_date_positions in splitter.split(unique_dates):
        train_dates = unique_dates[train_date_positions]
        test_dates = unique_dates[test_date_positions]
        train_positions = np.flatnonzero(normalized_dates.isin(train_dates).to_numpy())
        test_positions = np.flatnonzero(normalized_dates.isin(test_dates).to_numpy())
        splits.append((train_positions, test_positions))
    return splits


def _delivery_features(frame: pd.DataFrame) -> pd.DataFrame:
    leaked = POST_OUTCOME_FEATURES.intersection(DELIVERY_FEATURES)
    if leaked:
        raise ValueError(f"Post-outcome fields cannot be delivery features: {sorted(leaked)}")
    missing = set(DELIVERY_FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required delivery features: {sorted(missing)}")
    return frame.loc[:, DELIVERY_FEATURES].copy()


def _status_conditioned_predictions(
    train_frame: pd.DataFrame, test_frame: pd.DataFrame
) -> pd.Series:
    status_means = train_frame.groupby("OrderStatus")["DeliveryTimeMinutes"].mean()
    return (
        test_frame["OrderStatus"]
        .map(status_means)
        .fillna(train_frame["DeliveryTimeMinutes"].mean())
        .astype(float)
    )


def train_delivery_model(base: pd.DataFrame, project_dir: Path) -> dict:
    frame = base[
        base["DeliveryTimeMinutes"].notna()
        & base["OrderStatus"].isin(DELIVERED_STATUSES)
    ].copy()
    train_frame, test_frame, test_start = _chronological_train_test_split(frame)
    X_train = _delivery_features(train_frame)
    X_test = _delivery_features(test_frame)
    y_train = train_frame["DeliveryTimeMinutes"].astype(float)
    y_test = test_frame["DeliveryTimeMinutes"].astype(float)
    categorical = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    X_train[categorical] = X_train[categorical].astype("string").fillna("Unknown").astype(object)
    X_test[categorical] = X_test[categorical].astype("string").fillna("Unknown").astype(object)
    numeric = [column for column in DELIVERY_FEATURES if column not in categorical]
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
        "XGBoost": XGBRegressor(
            n_estimators=220, max_depth=2, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=5,
            n_jobs=1, objective="reg:squarederror", random_state=42, verbosity=0,
        ),
    }
    if not X_train.index.equals(y_train.index) or not X_test.index.equals(y_test.index):
        raise ValueError("Delivery features and target are not aligned after splitting")
    if train_frame["OrderDate"].max() >= test_start:
        raise ValueError("Training data must end before the chronological test period")
    results, fitted = {}, {}
    cv = _date_grouped_time_splits(train_frame, n_splits=3)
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
    status_conditioned_prediction = _status_conditioned_predictions(train_frame, test_frame)
    status_conditioned_metrics = {
        "MAE": float(mean_absolute_error(y_test, status_conditioned_prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, status_conditioned_prediction))),
        "R2": float(r2_score(y_test, status_conditioned_prediction)),
    }
    retrospective_summary = {
        "status": "retrospective_only",
        "conditioned_on": "Observed OrderStatus, which is known only after delivery",
        "not_for_pre_delivery_eta": True,
        "metrics": status_conditioned_metrics,
    }
    training_q1 = float(y_train.quantile(0.25))
    training_q3 = float(y_train.quantile(0.75))
    extreme_fence = training_q3 + 3 * (training_q3 - training_q1)
    typical_test = y_test <= extreme_fence
    typical_metrics = None
    if typical_test.any():
        typical_prediction = prediction[typical_test.to_numpy()]
        typical_actual = y_test.loc[typical_test].to_numpy()
        typical_baseline = np.full(len(typical_actual), float(y_train.mean()))
        typical_metrics = {
            "rows": int(typical_test.sum()),
            "MAE": float(mean_absolute_error(typical_actual, typical_prediction)),
            "RMSE": float(np.sqrt(mean_squared_error(typical_actual, typical_prediction))),
            "R2": float(r2_score(typical_actual, typical_prediction)),
            "mean_baseline_RMSE": float(
                np.sqrt(mean_squared_error(typical_actual, typical_baseline))
            ),
        }
    (project_dir / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, project_dir / "models" / "delivery_time_best_model.pkl")
    reports_dir = project_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "delivery_model_metrics.json").write_text(json.dumps(results, indent=2))
    (reports_dir / "delivery_retrospective_metrics.json").write_text(
        json.dumps(retrospective_summary, indent=2)
    )
    prediction_output = pd.DataFrame({
        "OrderID": test_frame.loc[X_test.index, "OrderID"].to_numpy(),
        "OrderDate": test_frame.loc[X_test.index, "OrderDate"].dt.strftime("%Y-%m-%d").to_numpy(),
        "Actual": y_test.to_numpy(),
        "Predicted": prediction,
        "ExtremeTargetByTrainingFence": y_test.gt(extreme_fence).to_numpy(),
    })
    if prediction_output["OrderID"].duplicated().any():
        raise ValueError("Delivery prediction output contains duplicate order IDs")
    prediction_output.to_csv(reports_dir / "delivery_predictions.csv", index=False)
    retrospective_output = pd.DataFrame({
        "OrderID": test_frame.loc[X_test.index, "OrderID"].to_numpy(),
        "OrderDate": test_frame.loc[X_test.index, "OrderDate"].dt.strftime("%Y-%m-%d").to_numpy(),
        "ObservedOrderStatus": test_frame.loc[X_test.index, "OrderStatus"].to_numpy(),
        "Actual": y_test.to_numpy(),
        "StatusConditionedPredicted": status_conditioned_prediction.to_numpy(),
    })
    retrospective_output.to_csv(
        reports_dir / "delivery_retrospective_predictions.csv", index=False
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
        "split_method": "chronological 80/20 by distinct order date",
        "test_start_date": test_start.strftime("%Y-%m-%d"),
        "cross_validation": "three expanding-window folds grouped by distinct order date",
        "test_split_used_for_exploratory_feature_comparisons": True,
        "baseline": baseline_metrics,
        "retrospective_status_conditioned_benchmark": retrospective_summary,
        "beats_baseline": baseline_metrics["RMSE"] > results[best_name].get(
            "TunedRMSE", results[best_name]["RMSE"]
        ),
        "test_rows": len(X_test),
        "production_readiness": {
            "status": "not_ready",
            "reason": (
                "Chronological test RMSE does not beat the mean baseline; "
                "this test period was used during exploratory comparisons; "
                "no live prediction API, operational event data, or monitoring is implemented."
            ),
            "features_exclude_post_outcome_fields": True,
            "requires_new_untouched_future_holdout": True,
        },
        "prediction_contract": {
            "prediction_point": "order placement using checkout-time and order-time context",
            "target": "delivery duration in minutes for eventually completed orders",
            "input_features": list(DELIVERY_FEATURES),
            "temporal_feature_policy": (
                "Realized daily weather and hour-aggregated traffic are excluded because "
                "they may contain information unavailable at order placement."
            ),
            "post_outcome_fields_excluded": sorted(POST_OUTCOME_FEATURES),
        },
        "target_audit": {
            "target_column": "DeliveryTimeMinutes",
            "unit": "minutes (source column name and PRD metric; source data dictionary unavailable)",
            "configured_valid_range_minutes": {"minimum_exclusive": 0, "maximum_inclusive": 300},
            "training_rows": len(X_train),
            "test_rows": len(X_test),
            "test_actual_range_minutes": [float(y_test.min()), float(y_test.max())],
            "test_prediction_range_minutes": [float(prediction.min()), float(prediction.max())],
            "training_extreme_outlier_fence_minutes": round(extreme_fence, 2),
            "training_rows_above_extreme_fence": int(y_train.gt(extreme_fence).sum()),
            "test_rows_above_training_fence": int((~typical_test).sum()),
            "best_model_test_metrics_on_all_rows": {
                "MAE": float(mean_absolute_error(y_test, prediction)),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, prediction))),
                "R2": float(r2_score(y_test, prediction)),
            },
            "best_model_test_metrics_on_typical_rows": typical_metrics,
            "extreme_targets_are_retained_in_training_and_full_test_metrics": True,
            "prediction_rows_include_order_id": True,
        },
    }