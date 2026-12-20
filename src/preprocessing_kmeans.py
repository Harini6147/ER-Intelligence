import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib
import os
df = pd.read_csv("data/raw_admissions.csv")
print("FIRST 5 ROWS:")
print(df.head())
print("\nDATASET SHAPE:")
print(df.shape)
print("\nCOLUMN NAMES:")
print(df.columns.tolist())
print("\nDATA TYPES:")
print(df.dtypes)
print("\nMISSING VALUES:")
print(df.isnull().sum())
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

date_columns = [
    "admittime",
    "dischtime",
    "deathtime",
    "edregtime",
    "edouttime"
]

for col in date_columns:
    df[col] = pd.to_datetime(df[col], errors="coerce")

df["los_hours"] = (
    df["dischtime"] - df["admittime"]
).dt.total_seconds() / 3600

print("\nCLEANED DATE COLUMNS:")
print(df[date_columns].dtypes)

print("\nPATIENT LENGTH OF STAY:")
print(df[["subject_id", "los_hours"]].head())

print("\nLOS STATISTICS:")
print(df["los_hours"].describe())

# HANDLE MISSING VALUES

df["language"] = df["language"].fillna("Unknown")
df["religion"] = df["religion"].fillna("Unknown")
df["marital_status"] = df["marital_status"].fillna("Unknown")

print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

print("\nINVALID DATE RECORDS:")
print("Missing admission dates:", df["admittime"].isnull().sum())
print("Missing discharge dates:", df["dischtime"].isnull().sum())

print("\nINVALID LOS RECORDS:")
print("Negative LOS:", (df["los_hours"] < 0).sum())
print("Zero LOS:", (df["los_hours"] == 0).sum())

# ALIGN DATES INTO A COMMON 30-DAY WINDOW

base_date = pd.Timestamp("2025-01-06")

def map_to_30_days(date):

    if pd.isna(date):
        return pd.NaT
    weekday = date.weekday()
    candidates = [
        base_date + pd.Timedelta(days=i)
        for i in range(30)
        if (base_date + pd.Timedelta(days=i)).weekday() == weekday
    ]
    slot = (date.day_of_year - 1) % len(candidates)
    new_date = candidates[slot]
    return new_date + pd.Timedelta(
        hours=date.hour,
        minutes=date.minute,
        seconds=date.second
    )
df["aligned_admittime"] = df["admittime"].apply(map_to_30_days)

shift = df["aligned_admittime"] - df["admittime"]

df["aligned_dischtime"] = df["dischtime"] + shift
df["aligned_edregtime"] = df["edregtime"] + shift
df["aligned_edouttime"] = df["edouttime"] + shift

df["aligned_los_hours"] = (
    df["aligned_dischtime"] - df["aligned_admittime"]
).dt.total_seconds() / 3600

print("\nDATE ALIGNMENT RESULTS:")
print(df[[
    "subject_id",
    "admittime",
    "aligned_admittime",
    "aligned_dischtime"
]].head())

print("\nORIGINAL LOS:")
print(df["los_hours"].head())

print("\nALIGNED LOS:")
print(df["aligned_los_hours"].head())


# STEP 10: CREATE HOURLY PATIENT DATA

start = df["aligned_admittime"].min().floor("h")
end = df["aligned_dischtime"].max().ceil("h")

hourly = pd.DataFrame({
    "timestamp": pd.date_range(
        start=start,
        end=end,
        freq="h"
    )
})

hourly["hour_of_day"] = hourly["timestamp"].dt.hour
hourly["day_of_week"] = hourly["timestamp"].dt.day_of_week
# Identify emergency admissions
df["is_emergency"] = (
    df["admission_type"] == "EMERGENCY"
).astype(int)

df["admission_hour"] = (
    df["aligned_admittime"].dt.floor("h")
)

admission_stats = df.groupby("admission_hour").agg(
    admissions_count=("subject_id", "count"),
    emergency_count=("is_emergency", "sum")
).reset_index()

admission_stats = admission_stats.rename(
    columns={"admission_hour": "timestamp"}
)

hourly = hourly.merge(
    admission_stats,
    on="timestamp",
    how="left"
)

hourly["admissions_count"] = (
    hourly["admissions_count"].fillna(0)
)

hourly["emergency_count"] = (
    hourly["emergency_count"].fillna(0)
)

hourly["emergency_pct"] = 0.0

mask = hourly["admissions_count"] > 0

hourly.loc[mask, "emergency_pct"] = (
    hourly.loc[mask, "emergency_count"]
    / hourly.loc[mask, "admissions_count"]
) * 100

hourly["active_patients"] = hourly["timestamp"].apply(
    lambda t: (
        (df["aligned_admittime"] <= t)
        & (df["aligned_dischtime"] > t)
    ).sum()
)

print("\nHOURLY PATIENT DATA:")
print(hourly.head(10))

print("\nHOURLY DATASET SHAPE:")
print(hourly.shape)

#CALCULATE ER DURATION

df["ed_duration_min"] = (
    df["aligned_edouttime"] - df["aligned_edregtime"]
).dt.total_seconds() / 60

df["ed_registration_hour"] = (
    df["aligned_edregtime"].dt.floor("h")
)

ed_stats = df.groupby("ed_registration_hour")[
    "ed_duration_min"
].mean().reset_index()

ed_stats = ed_stats.rename(columns={
    "ed_registration_hour": "timestamp",
    "ed_duration_min": "avg_ed_duration_min"
})

hourly = hourly.merge(
    ed_stats,
    on="timestamp",
    how="left"
)

print("\nER DURATION:")
print(df[["subject_id", "ed_duration_min"]].head())

print("\nHOURLY ER DURATION:")
print(hourly[["timestamp", "avg_ed_duration_min"]].head(10))

#CALCULATE BED OCCUPANCY

TOTAL_BEDS = 135

hourly["occupancy_pct"] = (
    hourly["active_patients"] / TOTAL_BEDS
) * 100

print("\nBED OCCUPANCY:")
print(hourly[[
    "timestamp",
    "active_patients",
    "occupancy_pct"
]].head(10))

print("\nMAXIMUM OCCUPANCY:")
print(hourly["occupancy_pct"].max())

# Select features for clustering
cluster_features = [
    "admissions_count",
    "emergency_pct",
    "avg_ed_duration_min"
]

training_rows = hourly["admissions_count"] > 0

X = hourly.loc[
    training_rows, cluster_features
].copy()

X["avg_ed_duration_min"] = (
    X["avg_ed_duration_min"].fillna(
        X["avg_ed_duration_min"].median()
    )
)

if len(X.drop_duplicates()) < 3:
    raise ValueError(
        "Not enough unique data points for 3 clusters"
    )

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(X_scaled)

hourly["arrival_cluster"] = -1

hourly.loc[
    training_rows, "arrival_cluster"
] = kmeans.labels_

print("\nK-MEANS CLUSTERING RESULTS:")
print(hourly["arrival_cluster"].value_counts())



# STEP 13: CREATE GRIDLOCK PREDICTION TARGET

future_occupancy = pd.concat(
    [
        hourly["occupancy_pct"].shift(-1),
        hourly["occupancy_pct"].shift(-2),
        hourly["occupancy_pct"].shift(-3),
        hourly["occupancy_pct"].shift(-4)
    ],
    axis=1
)

hourly["occupancy_next_4h_max"] = future_occupancy.max(axis=1)

# Create target and preserve missing values
hourly["gridlock_next_4h"] = pd.Series(
    pd.NA, index=hourly.index, dtype="Int64"
)

valid_rows = future_occupancy.notna().all(axis=1)

hourly.loc[valid_rows, "gridlock_next_4h"] = (
    hourly.loc[valid_rows, "occupancy_next_4h_max"] > 90
).astype("int64")

print("\nGRIDLOCK TARGET RESULTS:")
print(hourly["gridlock_next_4h"].value_counts(dropna=False))

print("\nMaximum occupancy:", hourly["occupancy_pct"].max())
print(
    "Gridlock-positive hours:",
    (hourly["gridlock_next_4h"] == 1).sum()
)
# SAVE PROCESSED DATA AND MODEL

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

df.to_csv("data/processed/patient_cleaned.csv", index=False)

hourly.to_csv("data/processed/hourly_processed.csv", index=False)

joblib.dump(kmeans, "models/kmeans_model.pkl")

joblib.dump(scaler, "models/kmeans_scaler.pkl")

print("\nSTEP 14 COMPLETED!")
print("Cleaned patient dataset saved.")
print("Hourly processed dataset saved.")
print("K-Means model saved.")
print("Scaler saved.")
