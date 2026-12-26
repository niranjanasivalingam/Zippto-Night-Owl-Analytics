
import pandas as pd
import duckdb
from pathlib import Path

# ==========================================
# ZIPPTO - NIGHT OWL BUSINESS ANALYSIS
# ==========================================

BASE = Path(__file__).resolve().parent
LAUNCH_DATE = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")

con = duckdb.connect(str(BASE / "zipto_analysis.db"))

print("\nZIPPTO NIGHT OWL ANALYSIS STARTED")

# 1. LOAD DATA
orders = pd.read_csv(BASE / "orders.csv")
customers = pd.read_csv(BASE / "customers.csv")
stores = pd.read_csv(BASE / "stores.csv")
riders = pd.read_csv(BASE / "riders.csv")
experiment = pd.read_csv(BASE / "experiment_assignment.csv")
rider_cost = pd.read_csv(BASE / "cost_rider_by_hour.csv")

print("\nRAW DATA")
print("Orders:", len(orders))
print("Customers:", len(customers))
print("Stores:", len(stores))
print("Riders:", len(riders))

# 2. DATA CLEANING

raw_count = len(orders)

orders = orders.drop_duplicates().copy()
duplicate_count = raw_count - len(orders)

orders["is_test"] = (
    orders["is_test"].astype(str).str.lower().isin(["true", "1", "yes"])
)

test_count = orders["is_test"].sum()
orders = orders[~orders["is_test"]].copy()

orders["status"] = orders["status"].astype(str).str.upper().str.strip()

# Normalize city names
city_map = {
    "BLR": "Bengaluru",
    "BANGALORE": "Bengaluru",
    "BENGALURU": "Bengaluru",
    "BOMBAY": "Mumbai",
    "MUMBAI": "Mumbai",
    "GURGAON": "Gurugram",
    "GURUGRAM": "Gurugram",
    "HYD": "Hyderabad",
    "HYDERABAD": "Hyderabad"
}

orders["clean_city"] = (
    orders["city"].astype(str).str.strip().str.upper().map(city_map)
)

# Convert timestamps to IST:
# UTC timestamps ending in Z are converted.
# Timestamps without Z are treated as IST.
def convert_to_ist(value):
    if pd.isna(value):
        return pd.NaT

    value = str(value).strip()

    try:
        if value.endswith("Z"):
            return pd.to_datetime(value, utc=True).tz_convert("Asia/Kolkata")

        dt = pd.Timestamp(value)

        if dt.tzinfo is None:
            return dt.tz_localize("Asia/Kolkata")

        return dt.tz_convert("Asia/Kolkata")

    except Exception:
        return pd.NaT


orders["created_at"] = orders["created_at"].apply(convert_to_ist)

orders = orders.dropna(subset=["created_at", "clean_city"]).copy()

orders["order_hour"] = orders["created_at"].apply(lambda x: x.hour)
orders["order_date"] = orders["created_at"].apply(lambda x: x.date())
orders["is_night"] = orders["order_hour"].between(0, 3)
orders["post_launch"] = orders["created_at"] >= LAUNCH_DATE

orders["net_gmv"] = orders["gmv"] - orders["discount"]

orders["on_time"] = (
    orders["delivered_minutes"] <= orders["promised_minutes"]
)

# 3. LOAD DATA INTO DUCKDB

con.register("orders_clean_df", orders)

con.execute("""
CREATE OR REPLACE TABLE orders_clean AS
SELECT * FROM orders_clean_df
""")

print("\nCLEANING SUMMARY")
print("Exact duplicates removed:", duplicate_count)
print("Test orders removed:", test_count)
print("Clean orders:", len(orders))

# 4. DELIVERED ORDERS

delivered = orders[
    (orders["status"] == "DELIVERED") &
    (orders["post_launch"])
].copy()

print("\nPOST-LAUNCH DELIVERED ORDERS:", len(delivered))

# 5. CITY-WISE NET GMV

gmv_city = (
    orders[orders["post_launch"]]
    .groupby("clean_city")["net_gmv"]
    .sum()
    .sort_values(ascending=False)
)

print("\nCITY-WISE NET GMV")
print(gmv_city)

# 6. DAY VS NIGHT ORDERS

night_orders = delivered[delivered["is_night"]]
day_orders = delivered[~delivered["is_night"]]

night_percentage = len(night_orders) / len(delivered) * 100

print("\nDAY VS NIGHT")
print("Day orders:", len(day_orders))
print("Night orders:", len(night_orders))
print("Night order percentage:", round(night_percentage, 2), "%")

# 7. AVERAGE ORDER VALUE

print("\nAOV ANALYSIS")

for name, data in [("Day", day_orders), ("Night", night_orders)]:
    gross_aov = data["gmv"].mean()
    net_aov = data["net_gmv"].mean()

    print(
        name,
        "Gross AOV:", round(gross_aov, 2),
        "Net AOV:", round(net_aov, 2)
    )

# 8. ON-TIME DELIVERY

print("\nON-TIME DELIVERY")

for name, data in [("Day", day_orders), ("Night", night_orders)]:
    on_time_rate = data["on_time"].mean() * 100
    print(name, round(on_time_rate, 2), "%")

# 9. RIDER COST

rider_cost["hour"] = pd.to_numeric(rider_cost["hour"])
rider_cost["rider_cost_per_order"] = pd.to_numeric(
    rider_cost["rider_cost_per_order"]
)

delivered = delivered.merge(
    rider_cost[["hour", "rider_cost_per_order"]],
    left_on="order_hour",
    right_on="hour",
    how="left"
)

delivered["rider_cost_per_order"] = (
    delivered["rider_cost_per_order"].fillna(0)
)

# 10. CONTRIBUTION MARGIN

delivered["net_revenue"] = (
    0.22 * delivered["net_gmv"] +
    delivered["delivery_fee"]
)

delivered["contribution"] = (
    delivered["net_revenue"] -
    7 -
    delivered["rider_cost_per_order"]
)

print("\nCONTRIBUTION MARGIN PER ORDER")

for name, data in [
    ("Day", delivered[~delivered["is_night"]]),
    ("Night", delivered[delivered["is_night"]])
]:
    print(name, round(data["contribution"].mean(), 2))

# 11. CITY-WISE NIGHT CONTRIBUTION

night = delivered[delivered["is_night"]].copy()

city_night = (
    night.groupby("clean_city")
    .agg(
        orders=("order_id", "count"),
        contribution=("contribution", "sum")
    )
    .reset_index()
)

number_of_nights = night["order_date"].nunique()

# Four night-enabled stores per city, ₹2,300 per store per night
city_night["fixed_store_cost"] = 4 * 2300 * number_of_nights

city_night["cm_per_order"] = (
    city_night["contribution"] -
    city_night["fixed_store_cost"]
) / city_night["orders"]

city_night.to_csv(BASE / "city_night_margin.csv", index=False)

print("\nCITY NIGHT MARGIN")
print(city_night)

# 12. NIGHT REPEAT CUSTOMER RATE

customer_night = (
    night.groupby("customer_id")
    .size()
)

repeat_customers = (customer_night >= 2).sum()
total_night_customers = len(customer_night)

repeat_rate = (
    repeat_customers / total_night_customers * 100
    if total_night_customers else 0
)

print("\nNIGHT REPEAT RATE:", round(repeat_rate, 2), "%")

# 13. REFUND RATE

print("\nREFUND RATE")

refunds = orders[
    (orders["status"] == "REFUNDED") &
    (orders["post_launch"])
].copy()

refunds["original_order_id"] = (
    refunds["order_id"].astype(str).str.replace(r"-R$", "", regex=True)
)

original_orders = orders[
    (orders["status"] != "REFUNDED") &
    (orders["post_launch"])
].copy()

original_orders["original_order_id"] = (
    original_orders["order_id"].astype(str)
)

refund_ids = set(refunds["original_order_id"])

original_orders["has_refund"] = (
    original_orders["original_order_id"].isin(refund_ids)
)

for name, data in [
    ("Day", original_orders[~original_orders["is_night"]]),
    ("Night", original_orders[original_orders["is_night"]])
]:
    rate = data["has_refund"].mean() * 100
    print(name, round(rate, 2), "%")

# 14. EXPERIMENT ANALYSIS

experiment["experiment_group"] = (
    experiment["experiment_group"].astype(str).str.strip()
)

experiment_orders = night.merge(
    experiment[["customer_id", "experiment_group"]],
    on="customer_id",
    how="inner"
)

customer_group_orders = (
    experiment_orders.groupby(
        ["customer_id", "experiment_group"]
    )
    .size()
    .reset_index(name="night_orders")
)

experiment_result = (
    customer_group_orders.groupby("experiment_group")
    .agg(
        users=("customer_id", "nunique"),
        avg_night_orders=("night_orders", "mean"),
        std_night_orders=("night_orders", "std")
    )
)

print("\nEXPERIMENT RESULTS")
print(experiment_result)

if "control" in experiment_result.index and "free_delivery" in experiment_result.index:
    control_mean = experiment_result.loc["control", "avg_night_orders"]
    free_mean = experiment_result.loc["free_delivery", "avg_night_orders"]

    lift = (free_mean - control_mean) / control_mean * 100

    print("Free delivery lift:", round(lift, 2), "%")

# 15. EXPORT ANALYSIS FILES

delivered.to_csv(BASE / "analysis_delivered.csv", index=False)
orders.to_csv(BASE / "analysis_all_orders.csv", index=False)

con.register("delivered_df", delivered)

con.execute("""
CREATE OR REPLACE TABLE analysis_delivered AS
SELECT * FROM delivered_df
""")

print("\nOUTPUT FILES CREATED")
print("1. analysis_delivered.csv")
print("2. analysis_all_orders.csv")
print("3. city_night_margin.csv")
print("4. zipto_analysis.db")

print("\nZIPTTO ANALYSIS COMPLETED SUCCESSFULLY!")

con.close()

