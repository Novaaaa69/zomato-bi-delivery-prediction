"""Feature engineering and analytical base table creation."""

from pathlib import Path
import pandas as pd
import numpy as np


DATASET_NAMES = (
    "cities", "customers", "restaurants", "menu", "delivery_partners",
    "promotions", "orders", "order_items", "payments",
    "customer_feedback", "weather", "traffic",
)


def build_analytical_base(cleaned_dir: Path) -> pd.DataFrame:
    data = {name: pd.read_csv(cleaned_dir / f"{name}.csv") for name in DATASET_NAMES}
    orders = data["orders"].copy()
    orders["OrderDate"] = pd.to_datetime(orders["OrderDate"], errors="coerce")
    orders["OrderTime"] = pd.to_datetime(orders["OrderTime"].astype("string"), format="%H:%M:%S", errors="coerce")

    base = orders.merge(
        data["customers"][["CustomerID", "City", "Membership", "RegistrationDate", "PreferredCuisine"]],
        on="CustomerID", how="left",
    ).merge(
        data["restaurants"][["RestaurantID", "Cuisine", "City", "Latitude", "Longitude", "Rating", "AverageCost"]],
        on="RestaurantID", how="left", suffixes=("", "_restaurant"),
    ).merge(
        data["delivery_partners"][["DeliveryPartnerID", "VehicleType", "City", "Rating", "AverageDeliveryTime"]],
        on="DeliveryPartnerID", how="left", suffixes=("", "_partner"),
    )

    base["RegistrationDate"] = pd.to_datetime(base["RegistrationDate"], errors="coerce")
    customer_restaurant_known = base["City"].notna() & base["City_restaurant"].notna()
    base["CustomerRestaurantCityMatch"] = (
        base["City"].eq(base["City_restaurant"])
        .where(customer_restaurant_known)
        .astype("boolean")
    )
    restaurant_partner_known = base["City_restaurant"].notna() & base["City_partner"].notna()
    base["RestaurantPartnerCityMatch"] = (
        base["City_restaurant"].eq(base["City_partner"])
        .where(restaurant_partner_known)
        .astype("boolean")
    )
    registration_known = base["OrderDate"].notna() & base["RegistrationDate"].notna()
    base["OrderBeforeRegistration"] = (
        base["OrderDate"].lt(base["RegistrationDate"])
        .where(registration_known)
        .astype("boolean")
    )

    item_totals = data["order_items"].groupby("OrderID", as_index=False).agg(
        OrderItemTotal=("TotalPrice", lambda values: values.sum(min_count=1))
    )
    base = base.merge(item_totals, on="OrderID", how="left", validate="one_to_one")
    base["OrderItemCostAbsDifference"] = (
        base["FoodCost"] - base["OrderItemTotal"]
    ).abs()

    hour = base["OrderTime"].dt.hour
    base["PeakHour"] = ((hour >= 12) & (hour <= 14) | (hour >= 19) & (hour <= 22)).astype(int)
    base["WeekendOrder"] = base["OrderDate"].dt.weekday.isin([5, 6]).astype(int)
    base["OrderMonth"] = base["OrderDate"].dt.to_period("M").astype("string")
    base["OrderHour"] = hour
    base["DayOfWeek"] = base["OrderDate"].dt.day_name()
    base["CustomerTenure"] = (
        base["OrderDate"] - pd.to_datetime(base["RegistrationDate"], errors="coerce")
    ).dt.days.clip(lower=0)

    base = base.merge(
        base.groupby("CustomerID").agg(
            AverageBasketValue=("FinalAmount", "mean"),
            CustomerLifetimeValue=("FinalAmount", "sum"),
        ),
        on="CustomerID", how="left",
    )
    base["OrderFrequency"] = base.groupby("CustomerID")["OrderID"].transform("count")

    restaurant_stats = base.groupby(["RestaurantID", "City_restaurant"]).agg(
        RestaurantOrderCount=("OrderID", "count"),
        RestaurantRevenue=("FinalAmount", "sum"),
    ).reset_index()
    base = base.merge(restaurant_stats, on=["RestaurantID", "City_restaurant"], how="left")
    base["RestaurantPopularity"] = base.groupby("City_restaurant")["RestaurantOrderCount"].rank(
        method="dense", ascending=False
    )
    city_partner_avg = base.groupby("City_partner")["AverageDeliveryTime"].transform("mean")
    base["DeliveryEfficiency"] = base["AverageDeliveryTime"] / city_partner_avg.replace(0, np.nan)

    weather = data["weather"].copy()
    weather["Date"] = pd.to_datetime(weather["Date"], errors="coerce")
    weather = weather.rename(columns={"City": "WeatherCity"})
    weather["WeatherCity"] = weather["WeatherCity"].astype("string")
    weather = weather.groupby(
        ["WeatherCity", "Date"], as_index=False
    ).agg(
        Rainfall=("Rainfall", "mean"),
        Temperature=("Temperature", "mean"),
        Humidity=("Humidity", "mean"),
        WeatherCondition=(
            "WeatherCondition",
            lambda values: values.mode().iloc[0] if not values.mode().empty else pd.NA,
        ),
    )
    base = base.merge(
        weather[["WeatherCity", "Date", "Rainfall", "Temperature", "Humidity", "WeatherCondition"]],
        left_on=["City_restaurant", "OrderDate"], right_on=["WeatherCity", "Date"], how="left",
        validate="many_to_one",
    )
    base["HasWeatherObservation"] = base["WeatherCity"].notna()
    base["RainImpact"] = pd.cut(
        base["Rainfall"], bins=[-np.inf, 0, 10, 30, np.inf],
        labels=["None", "Light", "Moderate", "Heavy"],
    ).astype("string")

    traffic = data["traffic"].copy()
    traffic["Date"] = pd.to_datetime(traffic["Date"], errors="coerce")
    traffic_time = traffic["Time"].astype("string")
    traffic_time_parsed = pd.to_datetime(
        traffic_time, format="%H:%M:%S", errors="coerce"
    ).fillna(pd.to_datetime(traffic_time, format="%H:%M", errors="coerce"))
    traffic["TrafficHour"] = traffic_time_parsed.dt.hour
    traffic = traffic.rename(columns={"City": "TrafficCity"})
    traffic["TrafficCity"] = traffic["TrafficCity"].astype("string")
    traffic = traffic.groupby(
        ["TrafficCity", "Date", "TrafficHour"], as_index=False
    ).agg(
        TrafficLevel=(
            "TrafficLevel",
            lambda values: values.mode().iloc[0] if not values.mode().empty else pd.NA,
        ),
        AverageSpeed=("AverageSpeed", "mean"),
    )
    base = base.merge(
        traffic[["TrafficCity", "Date", "TrafficHour", "TrafficLevel", "AverageSpeed"]],
        left_on=["City_restaurant", "OrderDate", "OrderHour"],
        right_on=["TrafficCity", "Date", "TrafficHour"], how="left",
        validate="many_to_one",
    )
    base["HasTrafficObservation"] = base["TrafficCity"].notna()
    base["TrafficScore"] = base["TrafficLevel"].map(
        {"Low": 1, "Moderate": 2, "High": 3, "Severe": 4}
    )

    feedback = data["customer_feedback"].groupby("OrderID").agg(
        CustomerRating=("CustomerRating", "mean"),
        DeliveryRating=("DeliveryRating", "mean"),
        FoodRating=("FoodRating", "mean"),
    ).reset_index()
    base = base.merge(feedback, on="OrderID", how="left")
    base["AverageRating"] = base[
        ["CustomerRating", "DeliveryRating", "FoodRating"]
    ].mean(axis=1)
    if len(base) != len(orders) or not base["OrderID"].is_unique:
        raise ValueError("Analytical base must contain exactly one row per order")
    return base


def summarize_data_quality(base: pd.DataFrame) -> dict:
    def flag_counts(column: str) -> dict[str, int]:
        values = base[column].astype("boolean")
        return {
            "true": int(values.eq(True).sum()),
            "false": int(values.eq(False).sum()),
            "unknown": int(values.isna().sum()),
        }

    cost_difference = base["OrderItemCostAbsDifference"].dropna()
    delivery_statuses = ("Delivered", "Delivered Late")
    delivery_rows = base[
        base["OrderStatus"].isin(delivery_statuses)
        & base["DeliveryTimeMinutes"].notna()
    ]
    return {
        "order_rows": len(base),
        "delivery_training_rows": len(delivery_rows),
        "customer_restaurant_city_match": flag_counts("CustomerRestaurantCityMatch"),
        "restaurant_partner_city_match": flag_counts("RestaurantPartnerCityMatch"),
        "order_before_registration": flag_counts("OrderBeforeRegistration"),
        "weather_observation": flag_counts("HasWeatherObservation"),
        "traffic_observation": flag_counts("HasTrafficObservation"),
        "order_item_cost": {
            "observed_differences": len(cost_difference),
            "within_2_currency_units": int(cost_difference.le(2).sum()),
            "mean_absolute_difference": (
                round(float(cost_difference.mean()), 2) if not cost_difference.empty else None
            ),
        },
    }


def save_analytical_base(base: pd.DataFrame, cleaned_dir: Path) -> None:
    base.to_csv(cleaned_dir / "analytical_base.csv", index=False)