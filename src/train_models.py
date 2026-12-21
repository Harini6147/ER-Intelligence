# ============================================================
# ER-INTELLIGENCE PROJECT
# MEMBER 2 - PREDICTIVE MODELING
#
# Model 1: Patient Length of Stay (LOS) Prediction
# Model 2: ER Gridlock Prediction (Next 4 Hours)
#
# Input:
#   data/processed/patient_cleaned.csv
#   data/processed/hourly_processed.csv
#
# Output:
#   models/los_model.pkl
#   models/gridlock_model.pkl
#   reports/model_metrics.json
# ============================================================

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATIENT_FILE = PROJECT_ROOT / "data" / "processed" / "patient_cleaned.csv"
HOURLY_FILE = PROJECT_ROOT / "data" / "processed" / "hourly_processed.csv"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LOS_MODEL_FILE = MODEL_DIR / "los_model.pkl"
GRIDLOCK_MODEL_FILE = MODEL_DIR / "gridlock_model.pkl"
METRICS_FILE = REPORT_DIR / "model_metrics.json"

# These eight features must remain compatible with Member 3's dashboard.
FEATURE_COLS = [
    "hour_of_day",
    "day_of_week",
    "admissions_count",
    "avg_ed_duration_min",
    "emergency_pct",
    "occupancy_pct",
    "active_patients",
    "arrival_cluster",
]

# ER-wing stress-test settings used by the dashboard.
ER_BEDS = 45
GRIDLOCK_THRESHOLD = 90.0
PREDICTION_HOURS = 4

RANDOM_STATE = 42


# ============================================================
# 2. LOAD MEMBER 1 DATA
# ============================================================

def load_data():
    print("\nLoading Member 1 datasets...")

    if not PATIENT_FILE.exists():
        raise FileNotFoundError(f"Patient file not found: {PATIENT_FILE}")

    if not HOURLY_FILE.exists():
        raise FileNotFoundError(f"Hourly file not found: {HOURLY_FILE}")

    patients = pd.read_csv(PATIENT_FILE)
    hourly = pd.read_csv(HOURLY_FILE)

    print("Patient dataset shape:", patients.shape)
    print("Hourly dataset shape:", hourly.shape)

    return patients, hourly


# ============================================================
# 3. PREPARE HOURLY FEATURES
# ============================================================

def prepare_hourly_data(hourly):
    print("\nPreparing hourly data...")

    hourly = hourly.copy()

    if "timestamp" not in hourly.columns:
        raise ValueError("Hourly dataset does not contain timestamp.")

    hourly["timestamp"] = pd.to_datetime(
        hourly["timestamp"],
        errors="coerce"
    )

    hourly = hourly.dropna(subset=["timestamp"])
    hourly = hourly.sort_values("timestamp").reset_index(drop=True)

    hourly["hour_of_day"] = hourly["timestamp"].dt.hour

    if "day_of_week" not in hourly.columns:
        hourly["day_of_week"] = hourly["timestamp"].dt.dayofweek

    required_defaults = {
        "admissions_count": 0,
        "avg_ed_duration_min": np.nan,
        "emergency_pct": 0,
        "active_patients": 0,
        "arrival_cluster": -1,
    }

    for column, default_value in required_defaults.items():
        if column not in hourly.columns:
            hourly[column] = default_value

    numeric_columns = [
        "hour_of_day",
        "day_of_week",
        "admissions_count",
        "avg_ed_duration_min",
        "emergency_pct",
        "active_patients",
        "arrival_cluster",
    ]

    for column in numeric_columns:
        hourly[column] = pd.to_numeric(
            hourly[column],
            errors="coerce"
        )

    hourly["hour_of_day"] = hourly["hour_of_day"].fillna(0)
    hourly["day_of_week"] = hourly["day_of_week"].fillna(0)
    hourly["admissions_count"] = hourly["admissions_count"].fillna(0)
    hourly["emergency_pct"] = hourly["emergency_pct"].fillna(0)
    hourly["active_patients"] = hourly["active_patients"].fillna(0)
    hourly["arrival_cluster"] = hourly["arrival_cluster"].fillna(-1)

    # Calculate ER-wing occupancy using the same 45-bed capacity
    # expected by Member 3's dashboard.
    hourly["occupancy_pct"] = (
        hourly["active_patients"] / ER_BEDS
    ) * 100

    hourly["occupancy_pct"] = hourly["occupancy_pct"].clip(
        lower=0,
        upper=100
    )

    # Fill missing ED duration with the dataset median.
    median_duration = hourly["avg_ed_duration_min"].median()

    if pd.isna(median_duration):
        median_duration = 330.0

    hourly["avg_ed_duration_min"] = (
        hourly["avg_ed_duration_min"].fillna(median_duration)
    )

    hourly[FEATURE_COLS] = hourly[FEATURE_COLS].replace(
        [np.inf, -np.inf],
        np.nan
    )

    hourly[FEATURE_COLS] = hourly[FEATURE_COLS].fillna(0)

    print("Hourly features prepared.")

    return hourly


# ============================================================
# 4. CREATE GRIDLOCK TARGET
# ============================================================

def create_gridlock_target(hourly):
    print("\nCreating 4-hour gridlock target...")

    hourly = hourly.copy()

    # For each hour, look at the occupancy in the following
    # four hours (not including the current hour).
    future_occupancy = pd.concat(
        [
            hourly["occupancy_pct"].shift(-step)
            for step in range(1, PREDICTION_HOURS + 1)
        ],
        axis=1
    )

    hourly["future_max_occupancy"] = future_occupancy.max(axis=1)

    # The final four rows do not have a complete four-hour future
    # window. Remove them instead of using current occupancy as
    # a substitute for missing future information.
    valid_rows = hourly["future_max_occupancy"].notna()
    hourly = hourly.loc[valid_rows].copy()

    hourly["gridlock_next_4h"] = (
        hourly["future_max_occupancy"] > GRIDLOCK_THRESHOLD
    ).astype(int)

    print("\nGridlock target distribution:")
    print(hourly["gridlock_next_4h"].value_counts())

    positive_rows = hourly[hourly["gridlock_next_4h"] == 1]

    if not positive_rows.empty:
        print("\nFirst gridlock records:")
        print(positive_rows.head().to_string(index=False))

        print("\nLast gridlock records:")
        print(positive_rows.tail().to_string(index=False))
    else:
        print("\nNo gridlock-positive records were created.")

    return hourly


# ============================================================
# 5. TRAIN LOS PREDICTION MODEL
# ============================================================

def train_los_model(patients, hourly):
    print("\n====================================")
    print("TRAINING LOS PREDICTION MODEL")
    print("====================================")

    patients = patients.copy()

    if "los_hours" not in patients.columns:
        raise ValueError("The patient dataset does not contain los_hours.")

    # Identify and standardize the patient admission timestamp.
    if "admission_hour" in patients.columns:
        patients["admission_hour"] = pd.to_datetime(
            patients["admission_hour"],
            errors="coerce"
        ).dt.floor("h")

    elif "aligned_admittime" in patients.columns:
        patients["admission_hour"] = pd.to_datetime(
            patients["aligned_admittime"],
            errors="coerce"
        ).dt.floor("h")

    elif "admittime" in patients.columns:
        patients["admission_hour"] = pd.to_datetime(
            patients["admittime"],
            errors="coerce"
        ).dt.floor("h")

    else:
        raise ValueError(
            "No admission time column found in patient dataset."
        )

    hourly_for_merge = hourly.copy()

    hourly_for_merge["timestamp"] = pd.to_datetime(
        hourly_for_merge["timestamp"],
        errors="coerce"
    ).dt.floor("h")

    hourly_for_merge = hourly_for_merge[
        ["timestamp"] + FEATURE_COLS
    ]

    # Match each patient with the hourly information at admission.
    los_data = patients.merge(
        hourly_for_merge,
        left_on="admission_hour",
        right_on="timestamp",
        how="left"
    )

    los_data["los_hours"] = pd.to_numeric(
        los_data["los_hours"],
        errors="coerce"
    )

    los_data = los_data[
        los_data["admission_hour"].notna()
        & los_data["los_hours"].notna()
        & (los_data["los_hours"] > 0)
    ].copy()

    # Fill missing model input values using the patient-training
    # dataset median for each feature.
    for column in FEATURE_COLS:
        if column not in los_data.columns:
            los_data[column] = np.nan

        los_data[column] = pd.to_numeric(
            los_data[column],
            errors="coerce"
        )

        median_value = los_data[column].median()

        if pd.isna(median_value):
            median_value = 0

        los_data[column] = los_data[column].fillna(median_value)

    los_data = los_data.sort_values(
        "admission_hour"
    ).reset_index(drop=True)

    X = los_data[FEATURE_COLS]
    y = los_data["los_hours"]

    print("LOS training rows:", len(los_data))

    if len(los_data) > 0:
        print("Average LOS:", round(float(y.mean()), 2), "hours")
        print("Median LOS:", round(float(y.median()), 2), "hours")

    if len(los_data) < 10:
        raise ValueError(
            "Not enough valid patient records to train LOS model."
        )

    # Keep the chronological split for LOS: older admissions train
    # the model and later admissions are used for evaluation.
    split_index = int(len(los_data) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Not enough patient records for train/test split.")

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions) if len(y_test) > 1 else None

    los_metrics = {
        "model": "RandomForestRegressor",
        "mae_hours": round(float(mae), 3),
        "rmse_hours": round(float(rmse), 3),
        "r2_score": round(float(r2), 3) if r2 is not None else None,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "evaluation_method": "chronological_80_20_split",
        "target": "los_hours",
        "features": FEATURE_COLS,
        "performance_note": (
            "Review the metrics carefully. A negative R2 means this "
            "model performed worse than predicting the test-set mean."
            if r2 is not None and r2 < 0
            else "Evaluate these results against a simple baseline."
        ),
    }

    print("\nLOS Model Results")
    print("MAE:", round(float(mae), 2), "hours")
    print("RMSE:", round(float(rmse), 2), "hours")
    print("R2 Score:", r2)

    # Refit on all valid records for dashboard use after evaluation.
    model.fit(X, y)
    joblib.dump(model, LOS_MODEL_FILE)

    print("\nLOS model saved to:", LOS_MODEL_FILE)

    return los_metrics


# ============================================================
# 6. TRAIN GRIDLOCK PREDICTION MODEL
# ============================================================

def train_gridlock_model(hourly):
    print("\n====================================")
    print("TRAINING GRIDLOCK PREDICTION MODEL")
    print("====================================")

    X = hourly[FEATURE_COLS].copy()
    y = hourly["gridlock_next_4h"].copy()

    print("Total hourly records:", len(X))
    print("\nTarget distribution:")
    print(y.value_counts())

    if y.nunique() < 2:
        raise ValueError(
            "Gridlock target has only one class. "
            "Check ER bed capacity and occupancy values."
        )

    class_counts = y.value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "There are not enough examples of each gridlock class "
            "to create a stratified train/test split."
        )

    # The 40 positive rows in this dataset occur in one continuous
    # gridlock episode. A chronological 80/20 split puts every
    # positive row in training and none in testing.
    #
    # Use a stratified random split for a preliminary model check so
    # both classes appear in the test set. Because nearby hourly rows
    # belong to the same episode, these metrics may be optimistic.
    # This is NOT independent validation on a separate gridlock event.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )
    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )
    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    if y_test.nunique() == 2:
        probabilities = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, probabilities)
    else:
        roc_auc = None

    gridlock_metrics = {
        "model": "RandomForestClassifier",
        "accuracy": round(float(accuracy), 3),
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "f1_score": round(float(f1), 3),
        "roc_auc": round(float(roc_auc), 3) if roc_auc is not None else None,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "training_positive_rows": int(y_train.sum()),
        "testing_positive_rows": int(y_test.sum()),
        "positive_gridlock_rows": int(y.sum()),
        "total_rows": int(len(y)),
        "evaluation_method": "stratified_random_80_20_preliminary",
        "validation_warning": (
            "The positive gridlock examples belong to one continuous "
            "episode. Randomly splitting adjacent hourly records can "
            "cause temporal leakage and optimistic metrics. Validate "
            "with additional independent gridlock episodes before "
            "claiming real-world predictive performance."
        ),
        "features": FEATURE_COLS,
    }

    print("\nGridlock Model Results")
    print("Accuracy:", round(float(accuracy), 3))
    print("Precision:", round(float(precision), 3))
    print("Recall:", round(float(recall), 3))
    print("F1 Score:", round(float(f1), 3))
    print("ROC-AUC:", roc_auc)

    print(
        "\nIMPORTANT: These are preliminary stratified-random "
        "evaluation results, not independent time-based validation."
    )

    # Retrain on all hourly data for dashboard predictions.
    model.fit(X, y)
    joblib.dump(model, GRIDLOCK_MODEL_FILE)

    print("\nGridlock model saved to:", GRIDLOCK_MODEL_FILE)

    return gridlock_metrics


# ============================================================
# 7. SAVE MODEL METRICS
# ============================================================

def save_metrics(los_metrics, gridlock_metrics):
    metrics = {
        "project": "ER-Intelligence",
        "member": "Member 2 - Predictive Modeling",
        "configuration": {
            "er_beds": ER_BEDS,
            "gridlock_threshold_pct": GRIDLOCK_THRESHOLD,
            "prediction_horizon_hours": PREDICTION_HOURS,
        },
        "los_model": los_metrics,
        "gridlock_model": gridlock_metrics,
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nMetrics saved to:", METRICS_FILE)


# ============================================================
# 8. MAIN FUNCTION
# ============================================================

def main():
    print("\n====================================")
    print("ER-INTELLIGENCE")
    print("MEMBER 2 - MACHINE LEARNING")
    print("====================================")

    patients, hourly = load_data()

    hourly = prepare_hourly_data(hourly)
    hourly = create_gridlock_target(hourly)

    los_metrics = train_los_model(
        patients,
        hourly
    )

    gridlock_metrics = train_gridlock_model(
        hourly
    )

    save_metrics(
        los_metrics,
        gridlock_metrics
    )

    print("\n====================================")
    print("ALL MODELS TRAINED SUCCESSFULLY!")
    print("====================================")

    print("\nGenerated files:")
    print("1.", LOS_MODEL_FILE)
    print("2.", GRIDLOCK_MODEL_FILE)
    print("3.", METRICS_FILE)


if __name__ == "__main__":
    main()
