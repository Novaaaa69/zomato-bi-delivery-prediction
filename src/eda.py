"""Exploratory analysis and visualization generation."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def generate_eda(base: pd.DataFrame, project_dir: Path) -> dict:
    images = project_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    frame = base.copy()
    frame["OrderDate"] = pd.to_datetime(frame["OrderDate"], errors="coerce")
    delivered = frame[frame["OrderStatus"].eq("Delivered")]

    chart_specs = []
    def save_matplotlib(name):
        chart_specs.append(name)
        plt.tight_layout()
        plt.savefig(images / f"mpl_{name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    plt.figure(figsize=(10, 6))
    delivered.groupby("City")["FinalAmount"].sum().sort_values().tail(10).plot(kind="barh")
    plt.title("Top 10 City Revenue")
    plt.xlabel("Revenue (INR)")
    save_matplotlib("01_revenue_by_city")

    plt.figure(figsize=(10, 6))
    delivered.groupby("Cuisine")["FinalAmount"].sum().sort_values().tail(10).plot(kind="barh")
    plt.title("Top Cuisine Revenue")
    plt.xlabel("Revenue (INR)")
    save_matplotlib("02_revenue_by_cuisine")

    monthly = delivered.groupby("OrderMonth")["FinalAmount"].sum()
    plt.figure(figsize=(12, 5))
    monthly.plot(marker="o")
    plt.title("Monthly Revenue Trend")
    plt.ylabel("Revenue (INR)")
    save_matplotlib("03_monthly_revenue")

    plt.figure(figsize=(10, 5))
    frame["OrderHour"].plot(kind="hist", bins=24)
    plt.title("Order Volume by Hour")
    plt.xlabel("Hour")
    save_matplotlib("04_peak_hour_histogram")

    plt.figure(figsize=(10, 6))
    plt.scatter(frame["TrafficScore"], frame["DeliveryTimeMinutes"], alpha=0.25)
    plt.title("Delivery Time vs Traffic Score")
    plt.xlabel("Traffic Score")
    plt.ylabel("Delivery Time (minutes)")
    save_matplotlib("05_delivery_vs_traffic")

    plt.figure(figsize=(10, 5))
    frame["FinalAmount"].dropna().plot(kind="hist", bins=40)
    plt.title("Order Value Distribution")
    plt.xlabel("Final Amount (INR)")
    save_matplotlib("06_order_value_distribution")

    plt.figure(figsize=(10, 5))
    frame["DeliveryTimeMinutes"].dropna().plot(kind="hist", bins=40)
    plt.title("Delivery Time Distribution")
    plt.xlabel("Minutes")
    save_matplotlib("07_delivery_time_distribution")

    plt.figure(figsize=(8, 6))
    frame["PaymentMethod"].fillna("Unknown").value_counts().plot(kind="pie", autopct="%1.1f%%")
    plt.title("Payment Method Share")
    plt.ylabel("")
    save_matplotlib("08_payment_method_share")

    plt.figure(figsize=(8, 6))
    frame["OrderStatus"].fillna("Unknown").value_counts().plot(kind="pie", autopct="%1.1f%%")
    plt.title("Order Status Share")
    plt.ylabel("")
    save_matplotlib("09_order_status_share")

    status_cuisine = pd.crosstab(frame["Cuisine"], frame["OrderStatus"])
    status_cuisine.loc[status_cuisine.sum(axis=1).sort_values().tail(10).index].plot(
        kind="bar", stacked=True, figsize=(12, 6)
    )
    plt.title("Order Status by Cuisine")
    plt.ylabel("Orders")
    save_matplotlib("10_status_by_cuisine")

    plt.figure(figsize=(12, 5))
    monthly.cumsum().plot(kind="area", alpha=0.7)
    plt.title("Cumulative Revenue Growth")
    plt.ylabel("Cumulative Revenue (INR)")
    save_matplotlib("11_cumulative_revenue")

    plt.figure(figsize=(10, 6))
    frame.boxplot(column="DeliveryTimeMinutes", by="VehicleType")
    plt.title("Delivery Time by Vehicle Type")
    plt.suptitle("")
    plt.ylabel("Minutes")
    save_matplotlib("12_delivery_by_vehicle")

    plt.figure(figsize=(10, 6))
    frame.boxplot(column="FinalAmount", by="Membership")
    plt.title("Basket Value by Membership")
    plt.suptitle("")
    plt.ylabel("Final Amount (INR)")
    save_matplotlib("13_basket_by_membership")

    plt.figure(figsize=(10, 5))
    frame.groupby("DayOfWeek")["OrderID"].count().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    ).plot(kind="bar")
    plt.title("Orders by Day of Week")
    plt.ylabel("Orders")
    save_matplotlib("14_orders_by_day")

    plt.figure(figsize=(10, 6))
    frame.groupby("City")["OrderID"].count().sort_values().tail(10).plot(kind="barh")
    plt.title("Order Volume by City")
    plt.xlabel("Orders")
    save_matplotlib("15_orders_by_city")

    numeric = frame.select_dtypes(include=[np.number])
    seaborn_charts = [
        ("01_correlation_heatmap", lambda: sns.heatmap(
            numeric[[
                column for column in ("FinalAmount", "DeliveryTimeMinutes", "TrafficScore",
                                      "Rainfall", "AverageDeliveryTime", "CustomerTenure")
                if column in numeric
            ]].corr(), annot=True, cmap="coolwarm")),
        ("02_pairplot", lambda: sns.pairplot(
            numeric[[
                column for column in ("FinalAmount", "DeliveryTimeMinutes", "TrafficScore",
                                      "AverageDeliveryTime")
                if column in numeric
            ]].dropna().head(1000))),
        ("03_order_status_count", lambda: sns.countplot(data=frame, y="OrderStatus")),
        ("04_payment_method_count", lambda: sns.countplot(data=frame, y="PaymentMethod")),
        ("05_delivery_violin_city", lambda: sns.violinplot(
            data=frame, x="City_restaurant", y="DeliveryTimeMinutes")),
        ("06_rating_strip_cuisine", lambda: sns.stripplot(
            data=frame.dropna(subset=["AverageRating"]).head(1500),
            x="Cuisine", y="AverageRating", jitter=True)),
        ("07_basket_box_membership", lambda: sns.boxplot(
            data=frame, x="Membership", y="FinalAmount")),
        ("08_delivery_vs_traffic_regression", lambda: sns.regplot(
            data=frame.dropna(subset=["DeliveryTimeMinutes", "TrafficScore"]),
            x="TrafficScore", y="DeliveryTimeMinutes", scatter_kws={"alpha":0.2})),
        ("09_delivery_kde", lambda: sns.kdeplot(
            data=frame, x="DeliveryTimeMinutes", fill=True)),
        ("10_food_cost_kde", lambda: sns.kdeplot(
            data=frame, x="FoodCost", fill=True)),
        ("11_delivery_box_city", lambda: sns.boxplot(
            data=frame, x="City_restaurant", y="DeliveryTimeMinutes")),
        ("12_rating_distribution", lambda: sns.histplot(
            data=frame, x="AverageRating", bins=20, kde=True)),
        ("13_rain_delivery_violin", lambda: sns.violinplot(
            data=frame, x="RainImpact", y="DeliveryTimeMinutes")),
        ("14_weekend_delivery_box", lambda: sns.boxplot(
            data=frame, x="WeekendOrder", y="DeliveryTimeMinutes")),
        ("15_membership_order_count", lambda: sns.countplot(
            data=frame, x="Membership")),
    ]
    for name, plotter in seaborn_charts:
        plt.figure(figsize=(11, 6))
        plotter()
        plt.title(name.replace("_", " ").title())
        save_matplotlib(name)
        # Matplotlib wrapper names are also valid output filenames.

    return {
        "matplotlib_charts": 15,
        "seaborn_charts": 15,
        "image_count": len(list(images.glob("*.png"))),
    }
