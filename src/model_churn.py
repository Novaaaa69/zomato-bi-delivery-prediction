"""Customer 60-day churn classification model comparison."""

from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def train_churn_model(cleaned_dir: Path, project_dir: Path) -> dict:
    orders = pd.read_csv(cleaned_dir / "orders.csv")
    customers = pd.read_csv(cleaned_dir / "customers.csv")
    orders["OrderDate"] = pd.to_datetime(orders["OrderDate"], errors="coerce")
    customer_orders = orders.merge(
        customers[["CustomerID", "City", "Age", "Membership", "RegistrationDate", "PreferredCuisine"]],
        on="CustomerID", how="inner",
    )
    snapshot = orders["OrderDate"].max()
    cutoff = snapshot - pd.Timedelta(days=60)
    before = customer_orders[customer_orders["OrderDate"] <= cutoff]
    after = customer_orders[
        (customer_orders["OrderDate"] > cutoff)
        & (customer_orders["OrderDate"] <= snapshot)
    ]
    active_after = set(after["CustomerID"])
    history = before.groupby("CustomerID").agg(
        OrderFrequency=("OrderID", "count"),
        AverageBasketValue=("FinalAmount", "mean"),
        CustomerLifetimeValue=("FinalAmount", "sum"),
        LastOrderDate=("OrderDate", "max"),
    ).reset_index()
    frame = customers.merge(history, on="CustomerID", how="inner")
    frame["Churn"] = (~frame["CustomerID"].isin(active_after)).astype(int)
    frame["AverageBasketValue"] = frame["AverageBasketValue"].fillna(0)
    frame["CustomerLifetimeValue"] = frame["CustomerLifetimeValue"].fillna(0)
    frame["Recency"] = (cutoff - frame["LastOrderDate"]).dt.days
    frame["Age"] = pd.to_numeric(frame["Age"], errors="coerce")

    features = ["Age", "City", "Membership", "PreferredCuisine", "OrderFrequency",
                "AverageBasketValue", "CustomerLifetimeValue", "Recency"]
    X, y = frame[features], frame["Churn"]
    if y.nunique() < 2:
        raise RuntimeError("Churn label has only one class; cannot train a classifier")
    categorical = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric = [column for column in features if column not in categorical]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "DecisionTree": DecisionTreeClassifier(random_state=42, class_weight="balanced", max_depth=10),
        "RandomForest": RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced", n_jobs=-1, max_depth=12),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    results, fitted, probabilities = {}, {}, {}
    baseline_prediction = pd.Series(1, index=y_test.index)
    baseline_scores = pd.Series(1.0, index=y_test.index)
    results["AlwaysChurnBaseline"] = {
        "Accuracy": float(accuracy_score(y_test, baseline_prediction)),
        "Precision": float(precision_score(y_test, baseline_prediction, zero_division=0)),
        "Recall": float(recall_score(y_test, baseline_prediction, zero_division=0)),
        "F1": float(f1_score(y_test, baseline_prediction, zero_division=0)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_test, baseline_prediction)),
        "ROC_AUC": float(roc_auc_score(y_test, baseline_scores)),
        "AveragePrecision": float(average_precision_score(y_test, baseline_scores)),
        "PredictedChurnRate": float(baseline_prediction.mean()),
    }
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        proba = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "Accuracy": float(accuracy_score(y_test, prediction)),
            "Precision": float(precision_score(y_test, prediction, zero_division=0)),
            "Recall": float(recall_score(y_test, prediction, zero_division=0)),
            "F1": float(f1_score(y_test, prediction, zero_division=0)),
            "BalancedAccuracy": float(balanced_accuracy_score(y_test, prediction)),
            "ROC_AUC": float(roc_auc_score(y_test, proba)),
            "AveragePrecision": float(average_precision_score(y_test, proba)),
            "PredictedChurnRate": float(prediction.mean()),
        }
        fitted[name] = pipeline
        probabilities[name] = proba

    best_name = max(fitted, key=lambda name: results[name]["ROC_AUC"])
    best_model = fitted[best_name]
    prediction = best_model.predict(X_test)
    proba = probabilities[best_name]
    (project_dir / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, project_dir / "models" / "churn_best_model.pkl")
    reports_dir = project_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "churn_model_metrics.json").write_text(json.dumps(results, indent=2))
    output = X_test.copy()
    output["ActualChurn"] = y_test
    output["PredictedChurn"] = prediction
    output["ChurnProbability"] = proba
    output.to_csv(reports_dir / "churn_predictions.csv", index=False)
    pd.DataFrame(
        confusion_matrix(y_test, prediction),
        index=["ActualNoChurn", "ActualChurn"],
        columns=["PredictedNoChurn", "PredictedChurn"],
    ).to_csv(reports_dir / "churn_confusion_matrix.csv")
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.figure(figsize=(8, 5))
    plt.plot(fpr, tpr, label=best_name)
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Churn ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(project_dir / "images" / "churn_roc_curve.png", dpi=150)
    plt.close()

    estimator = getattr(best_model.named_steps["model"], "feature_importances_", None)
    if estimator is not None:
        names = best_model.named_steps["preprocessor"].get_feature_names_out()
        importance = pd.DataFrame({
            "Feature": names,
            "Importance": estimator,
        }).sort_values("Importance", ascending=False).head(10)
        importance.to_csv(reports_dir / "churn_feature_importance.csv", index=False)
    return {
        "results": results,
        "best_model": best_name,
        "best_model_roc_auc": results[best_name]["ROC_AUC"],
        "churn_prevalence": float(y.mean()),
        "eligible_customers": len(frame),
        "test_rows": len(X_test),
    }