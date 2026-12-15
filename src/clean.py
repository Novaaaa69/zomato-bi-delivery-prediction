"""Cleaning and validation pipeline for the Zomato operational datasets."""

from pathlib import Path
import pandas as pd


CITY_ALIASES = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
}


def clean_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def canonicalize_cities(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    for name, frame in frames.items():
        if "City" in frame.columns:
            frame = frame.copy()
            frame["City"] = clean_text(frame["City"])
            low = frame["City"].str.lower()
            for alias, canonical in CITY_ALIASES.items():
                frame.loc[low == alias, "City"] = canonical
            frames[name] = frame
    return frames


def parse_mixed_date(series: pd.Series) -> pd.Series:
    values = clean_text(series)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    formats = ("%Y-%m-%d", "%Y.%m.%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d")
    remaining = pd.Series(True, index=series.index)
    for date_format in formats:
        found = pd.to_datetime(values, format=date_format, errors="coerce")
        parsed = parsed.where(~remaining, found)
        remaining = parsed.isna()
    return parsed


def numeric_with_bounds(series: pd.Series, minimum=None, maximum=None) -> pd.Series:
    result = pd.to_numeric(series, errors="coerce")
    if minimum is not None:
        result = result.mask(result < minimum)
    if maximum is not None:
        result = result.mask(result > maximum)
    return result


def clean_datasets(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    frames = canonicalize_cities(frames)
    cleaned = {name: frame.drop_duplicates().copy() for name, frame in frames.items()}

    c = cleaned["cities"]
    c["Population"] = numeric_with_bounds(c["Population"], 1)
    c["AverageIncome"] = numeric_with_bounds(c["AverageIncome"], 0)

    cu = cleaned["customers"]
    cu["Age"] = numeric_with_bounds(cu["Age"], 0, 100)
    cu["Age"] = cu["Age"].fillna(cu["Age"].median())
    cu["Phone"] = cu["Phone"].astype("string").str.replace(r"\D", "", regex=True)
    cu.loc[cu["Phone"].str.len().ne(10), "Phone"] = pd.NA
    cu["Pincode"] = cu["Pincode"].astype("string").str.extract(r"(\d{6})", expand=False)
    cu["RegistrationDate"] = parse_mixed_date(cu["RegistrationDate"])
    cu["Membership"] = clean_text(cu["Membership"]).fillna("Basic")
    cu["TotalOrders"] = numeric_with_bounds(cu["TotalOrders"], 0).fillna(0)
    cu = cu.drop_duplicates(subset=["CustomerID"])

    r = cleaned["restaurants"]
    r["Rating"] = numeric_with_bounds(r["Rating"], 1, 5).fillna(cleaned["restaurants"]["Rating"].median())
    r["AverageCost"] = numeric_with_bounds(r["AverageCost"], 0)
    r["Latitude"] = numeric_with_bounds(r["Latitude"], -90, 90)
    r["Longitude"] = numeric_with_bounds(r["Longitude"], -180, 180)
    r = r.drop_duplicates(subset=["RestaurantID"])

    m = cleaned["menu"]
    m["Price"] = numeric_with_bounds(m["Price"], 0)
    m["PreparationTime"] = numeric_with_bounds(m["PreparationTime"], 0)
    m["Calories"] = numeric_with_bounds(m["Calories"], 0)
    m = m.drop_duplicates(subset=["FoodItemID"])

    dp = cleaned["delivery_partners"]
    dp["Age"] = numeric_with_bounds(dp["Age"], 16, 70)
    dp["Rating"] = numeric_with_bounds(dp["Rating"], 1, 5).fillna(cleaned["delivery_partners"]["Rating"].median())
    dp["CompletedDeliveries"] = numeric_with_bounds(dp["CompletedDeliveries"], 0).fillna(0)
    dp["AverageDeliveryTime"] = numeric_with_bounds(dp["AverageDeliveryTime"], 0)
    dp["JoiningDate"] = parse_mixed_date(dp["JoiningDate"])
    dp = dp.drop_duplicates(subset=["DeliveryPartnerID"])

    p = cleaned["promotions"]
    p["DiscountPercentage"] = numeric_with_bounds(p["DiscountPercentage"], 0, 100)
    p["StartDate"] = parse_mixed_date(p["StartDate"])
    p["EndDate"] = parse_mixed_date(p["EndDate"])
    p = p[p["EndDate"].isna() | (p["EndDate"] >= p["StartDate"])].drop_duplicates(subset=["CouponCode"])

    o = cleaned["orders"]
    o["OrderDate"] = parse_mixed_date(o["OrderDate"])
    o["OrderTime"] = pd.to_datetime(o["OrderTime"].astype("string"), format="%H:%M:%S", errors="coerce").dt.time
    o["DeliveryTimeMinutes"] = numeric_with_bounds(o["DeliveryTimeMinutes"], 0, 300)
    delivery_iqr = o["DeliveryTimeMinutes"].quantile(0.75) - o["DeliveryTimeMinutes"].quantile(0.25)
    delivery_upper = o["DeliveryTimeMinutes"].quantile(0.75) + (3 * delivery_iqr)
    delivery_cap = max(float(delivery_upper), float(o["DeliveryTimeMinutes"].quantile(0.99)))
    o["DeliveryTimeMinutes"] = o["DeliveryTimeMinutes"].clip(upper=delivery_cap)
    for column in ("FoodCost", "DeliveryFee", "Discount", "GST", "FinalAmount"):
        o[column] = numeric_with_bounds(o[column], 0)
    o["OrderStatus"] = clean_text(o["OrderStatus"])
    o["CouponCode"] = clean_text(o["CouponCode"]).replace("", pd.NA)
    o = o.drop_duplicates(subset=["OrderID"])

    oi = cleaned["order_items"]
    oi["Quantity"] = numeric_with_bounds(oi["Quantity"], 1)
    oi["UnitPrice"] = numeric_with_bounds(oi["UnitPrice"], 0)
    oi["TotalPrice"] = numeric_with_bounds(oi["TotalPrice"], 0)
    oi = oi.drop_duplicates(subset=["OrderItemID"])

    pay = cleaned["payments"]
    pay["PaymentDate"] = parse_mixed_date(pay["PaymentDate"])
    pay = pay.drop_duplicates(subset=["PaymentID"])

    fb = cleaned["customer_feedback"]
    for column in ("CustomerRating", "DeliveryRating", "FoodRating"):
        fb[column] = numeric_with_bounds(fb[column], 1, 5)
    fb["Review"] = clean_text(fb["Review"]).fillna("")
    fb = fb.drop_duplicates(subset=["FeedbackID"])

    weather = cleaned["weather"]
    weather["Date"] = parse_mixed_date(weather["Date"])
    weather["Temperature"] = numeric_with_bounds(weather["Temperature"], -10, 60)
    weather["Rainfall"] = numeric_with_bounds(weather["Rainfall"], 0)
    weather["Humidity"] = numeric_with_bounds(weather["Humidity"], 0, 100)
    weather = weather.drop_duplicates(subset=["WeatherID"])

    traffic = cleaned["traffic"]
    traffic["Date"] = parse_mixed_date(traffic["Date"])
    traffic_time = traffic["Time"].astype("string")
    traffic["Time"] = pd.to_datetime(
        traffic_time, format="%H:%M:%S", errors="coerce"
    ).fillna(pd.to_datetime(traffic_time, format="%H:%M", errors="coerce")).dt.time
    traffic["AverageSpeed"] = numeric_with_bounds(traffic["AverageSpeed"], 0)
    traffic = traffic.drop_duplicates(subset=["TrafficID"])

    cleaned.update({
        "cities": c, "customers": cu, "restaurants": r, "menu": m,
        "delivery_partners": dp, "promotions": p, "orders": o,
        "order_items": oi, "payments": pay, "customer_feedback": fb,
        "weather": weather, "traffic": traffic,
    })
    return remove_orphans(cleaned)


def remove_orphans(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    city_names = set(frames["cities"]["City"].dropna())
    for name in ("customers", "restaurants", "delivery_partners", "weather", "traffic"):
        frames[name] = frames[name][frames[name]["City"].isin(city_names)]

    valid_customers = set(frames["customers"]["CustomerID"])
    valid_restaurants = set(frames["restaurants"]["RestaurantID"])
    valid_partners = set(frames["delivery_partners"]["DeliveryPartnerID"])
    valid_coupons = set(frames["promotions"]["CouponCode"].dropna())
    o = frames["orders"]
    o = o[
        o["CustomerID"].isin(valid_customers)
        & o["RestaurantID"].isin(valid_restaurants)
        & o["DeliveryPartnerID"].isin(valid_partners)
        & o["OrderDate"].notna()
    ]
    o["CouponCode"] = o["CouponCode"].where(o["CouponCode"].isin(valid_coupons), pd.NA)
    frames["orders"] = o

    valid_orders = set(o["OrderID"])
    frames["order_items"] = frames["order_items"][frames["order_items"]["OrderID"].isin(valid_orders)]
    frames["payments"] = frames["payments"][frames["payments"]["OrderID"].isin(valid_orders)]
    frames["customer_feedback"] = frames["customer_feedback"][frames["customer_feedback"]["OrderID"].isin(valid_orders)]
    frames["menu"] = frames["menu"][frames["menu"]["RestaurantID"].isin(valid_restaurants)]
    valid_items = set(frames["menu"]["FoodItemID"])
    frames["order_items"] = frames["order_items"][frames["order_items"]["FoodItemID"].isin(valid_items)]
    return frames


def save_cleaned(frames: dict[str, pd.DataFrame], cleaned_dir: Path) -> None:
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(cleaned_dir / f"{name}.csv", index=False)