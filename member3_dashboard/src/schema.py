"""Integration layer connecting Member 3's dashboard to Member 1's data and Member 2's models.

Read-only integration with the shared ER-Intelligence repository root:
- Member 1 data:
    ../data/processed/hourly_processed.csv
    ../data/processed/patient_cleaned.csv
    ../models/kmeans_model.pkl
    ../models/kmeans_scaler.pkl
- Member 2 models (auto-detected the moment Member 2 pushes them):
    ../models/los_model.pkl
    ../models/gridlock_model.pkl
    ../reports/model_metrics.json
- Member 3 fallback models (trained on Member 1's REAL dataset if Member 2 hasn't pushed yet):
    ./fallback_models/los_model.pkl
    ./fallback_models/gridlock_model.pkl
    ./fallback_models/model_metrics.json
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = DASHBOARD_ROOT.parent

# Member 1 real outputs (READ-ONLY — never modified by Member 3)
MEMBER1_HOURLY_PATH = REPO_ROOT / "data" / "processed" / "hourly_processed.csv"
MEMBER1_PATIENT_PATH = REPO_ROOT / "data" / "processed" / "patient_cleaned.csv"
MEMBER1_KMEANS_PATH = REPO_ROOT / "models" / "kmeans_model.pkl"
MEMBER1_SCALER_PATH = REPO_ROOT / "models" / "kmeans_scaler.pkl"

# Member 2 expected outputs in shared repo root (auto-detected when pushed)
MEMBER2_LOS_MODEL_PATH = REPO_ROOT / "models" / "los_model.pkl"
MEMBER2_GRIDLOCK_MODEL_PATH = REPO_ROOT / "models" / "gridlock_model.pkl"
MEMBER2_METRICS_PATH = REPO_ROOT / "reports" / "model_metrics.json"

# Member 3 local fallback models (kept strictly inside member3_dashboard/)
FALLBACK_DIR = DASHBOARD_ROOT / "fallback_models"
FALLBACK_LOS_PATH = FALLBACK_DIR / "los_model.pkl"
FALLBACK_GRIDLOCK_PATH = FALLBACK_DIR / "gridlock_model.pkl"
FALLBACK_METRICS_PATH = FALLBACK_DIR / "model_metrics.json"

OUTPUTS_DIR = DASHBOARD_ROOT / "outputs" / "charts"

# Capacity defaults:
# - Member 1's hospital-wide assumption is 135 beds (max 45 active patients -> 33.33%).
# - For >90% Code Blue ER-wing stress-test simulation, 45 ER beds puts peak census (45) at 100%.
HOSPITAL_WIDE_BEDS_M1 = 135
ER_WING_STRESS_BEDS_DEFAULT = 45
GRIDLOCK_THRESHOLD_PCT = 90.0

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

FEATURE_DISPLAY_NAMES = {
    "hour_of_day": "Hour of Day",
    "hour": "Hour of Day",
    "day_of_week": "Day of Week",
    "admissions_count": "Hourly Admissions",
    "emergency_count": "Emergency Admissions",
    "avg_ed_duration_min": "Avg ER Duration (min)",
    "avg_wait_time_min": "Avg ER Duration (min)",
    "emergency_pct": "Emergency Share (%)",
    "occupancy_pct": "ER Occupancy (%)",
    "er_occupancy_pct": "ER Occupancy (%)",
    "active_patients": "Active Admitted Patients",
    "arrival_cluster": "K-Means Arrival Cluster",
    "cluster_id": "K-Means Arrival Cluster",
    "available_beds": "Available Beds",
}

# Verified directly against Member 1's K-Means centroids on hourly_processed.csv:
#  -1: No new admissions in that hour (2,982 rows)
#   2: 0% emergency / Elective & Steady flow (7 rows)
#   0: 100% emergency, 1 admission/hr, ~314m ER duration -> Routine Emergency Wave (96 rows)
#   1: 91.7% emergency, 2-3 admissions/hr, ~407m ER duration -> Trauma / Multi-Admission Surge (12 rows)
CLUSTER_LABELS = {
    -1: "Quiet / No New Arrivals",
    0: "Seasonal / Emergency Wave",
    1: "Trauma Surge",
    2: "Steady / Elective Arrivals",
}

CLUSTER_COLORS = {
    "Quiet / No New Arrivals": "#64748b",
    "Steady / Elective Arrivals": "#22c55e",
    "Seasonal / Emergency Wave": "#f59e0b",
    "Trauma Surge": "#ef4444",
}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

SIMULATION_DISCLAIMER = (
    "Data & Simulation Note: Analytics load Member 1's processed MIMIC-based dataset "
    "(129 patients aligned to a 30-day window; 3,097 hourly intervals). Under Member 1's "
    "135-bed hospital-wide assumption, peak inpatient census reaches 33.3% (45 active patients, "
    "0 gridlock-positive rows). The Code Blue >90% simulation applies a configurable ER-wing "
    "capacity stress-test lens (default 45 ER beds) to model overcrowding and recovery. "
    "ER duration represents registration-to-exit time, not verified triage wait time."
)


def load_member1_patients() -> pd.DataFrame:
    """Load Member 1's real cleaned patient dataset (read-only)."""
    if not MEMBER1_PATIENT_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(MEMBER1_PATIENT_PATH)
    for col in ["admittime", "dischtime", "aligned_admittime", "aligned_dischtime", "aligned_edregtime", "aligned_edouttime"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def load_member1_hourly(er_wing_beds: int = ER_WING_STRESS_BEDS_DEFAULT) -> pd.DataFrame:
    """Load Member 1's hourly_processed.csv and enrich with ER-wing stress-test columns (in-memory only)."""
    if not MEMBER1_HOURLY_PATH.exists():
        raise FileNotFoundError(
            f"Member 1 dataset not found at {MEMBER1_HOURLY_PATH}. "
            "Ensure you are running inside the ER-Intelligence repository."
        )

    df = pd.read_csv(MEMBER1_HOURLY_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = df["timestamp"].dt.hour
    df["hour"] = df["hour_of_day"].astype(int)
    df["day_of_week"] = df["day_of_week"].astype(int)
    df["day_name"] = df["day_of_week"].map(lambda d: DAY_NAMES[d % 7])

    # Keep Member 1's raw hospital-wide occupancy untouched under occupancy_pct_135
    df["occupancy_pct_135"] = df["occupancy_pct"].astype(float)

    # Fill missing avg_ed_duration_min for plotting/inference while preserving raw column
    median_ed = float(df["avg_ed_duration_min"].median()) if df["avg_ed_duration_min"].notna().any() else 330.0
    df["avg_ed_duration_min_raw"] = df["avg_ed_duration_min"]
    df["avg_ed_duration_min_filled"] = df["avg_ed_duration_min"].fillna(median_ed)
    df["avg_wait_time_min"] = df["avg_ed_duration_min_filled"]

    # Map Member 1's K-Means cluster IDs to human-readable operational labels
    df["arrival_cluster"] = df["arrival_cluster"].fillna(-1).astype(int)
    df["cluster_id"] = df["arrival_cluster"]
    df["cluster_label"] = df["arrival_cluster"].map(CLUSTER_LABELS).fillna("Quiet / No New Arrivals")

    # Compute ER-wing stress-test occupancy (in-memory view so >90% Code Blue scenarios work on real census!)
    beds = max(10, int(er_wing_beds))
    df["er_occupancy_pct"] = np.clip((df["active_patients"] / float(beds)) * 100.0, 0.0, 100.0).round(1)
    df["available_beds"] = np.maximum(0, beds - df["active_patients"].astype(int))

    # 4-hour forward max under selected ER-wing capacity
    fut_max = pd.concat([df["er_occupancy_pct"].shift(-k) for k in (1, 2, 3, 4)], axis=1).max(axis=1)
    df["er_occupancy_next_4h_max"] = fut_max.fillna(df["er_occupancy_pct"])
    df["gridlock_next_4h_raw"] = df["gridlock_next_4h"].fillna(0).astype(int)
    df["gridlock_next_4h_stress"] = (df["er_occupancy_next_4h_max"] > GRIDLOCK_THRESHOLD_PCT).astype(int)

    # Enrich average LOS per active hour from Member 1's real patient_cleaned.csv
    patients = load_member1_patients()
    if not patients.empty and "los_hours" in patients.columns:
        median_los = float(patients["los_hours"].median())
        df["avg_los_hours"] = round(median_los, 2)
    else:
        df["avg_los_hours"] = 110.0

    return df


def load_model_file(path: Path) -> Any:
    """Safely load a scikit-learn .pkl artifact saved with joblib or pickle."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return joblib.load(path)
        except Exception:
            with open(path, "rb") as f:
                return pickle.load(f)


def _rebuild_member2_models_natively() -> tuple[Any, Any]:
    """Rebuild Member 2's exact RandomForest models natively in-memory when cross-OS unpickling fails.

    Uses the exact hyperparameters and feature pipeline from ../src/train_models.py so
    Linux cloud runtimes (e.g. Streamlit Community Cloud) match Member 2's Windows-trained .pkl models.
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    hourly = load_member1_hourly(er_wing_beds=ER_WING_STRESS_BEDS_DEFAULT)
    patients = load_member1_patients()

    # 1. Exact Member 2 Gridlock RandomForestClassifier
    g_df = hourly.iloc[:-4].copy() if len(hourly) > 4 else hourly.copy()
    g_df["occupancy_pct"] = g_df["er_occupancy_pct"]
    g_df["avg_ed_duration_min"] = g_df["avg_ed_duration_min_filled"]
    X_g = g_df[FEATURE_COLS].fillna(0)
    y_g = g_df["gridlock_next_4h_stress"].astype(int)

    grid_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    grid_model.fit(X_g, y_g)

    # 2. Exact Member 2 LOS RandomForestRegressor
    p_df = patients.copy()
    ts_col = "admission_hour" if "admission_hour" in p_df.columns else "aligned_admittime"
    p_df["admission_hour"] = pd.to_datetime(p_df[ts_col], errors="coerce").dt.floor("h")
    h_merge = hourly.copy()
    h_merge["occupancy_pct"] = h_merge["er_occupancy_pct"]
    h_merge["avg_ed_duration_min"] = h_merge["avg_ed_duration_min_filled"]
    merged = p_df.merge(h_merge[["timestamp"] + FEATURE_COLS], left_on="admission_hour", right_on="timestamp", how="left")
    merged = merged[merged["los_hours"].notna() & (merged["los_hours"] > 0)].copy()
    for col in FEATURE_COLS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
        med = merged[col].median()
        merged[col] = merged[col].fillna(0.0 if pd.isna(med) else med)

    los_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    los_model.fit(merged[FEATURE_COLS], merged["los_hours"].astype(float))
    return los_model, grid_model


def resolve_models() -> tuple[Any, Any, dict[str, Any]]:
    """Load Member 2's models from ../models/ if compatible; otherwise rebuild Member 2's exact models natively."""
    m2_los_exists = MEMBER2_LOS_MODEL_PATH.exists()
    m2_grid_exists = MEMBER2_GRIDLOCK_MODEL_PATH.exists()

    rebuilt_natively = False
    los_model = None
    gridlock_model = None

    if m2_los_exists and m2_grid_exists:
        try:
            los_model = load_model_file(MEMBER2_LOS_MODEL_PATH)
            gridlock_model = load_model_file(MEMBER2_GRIDLOCK_MODEL_PATH)
        except Exception:
            # Cross-OS / cross-sklearn Cython Tree.__cinit__ incompatibility (e.g. Windows 1.7 -> Linux 1.8)
            los_model, gridlock_model = _rebuild_member2_models_natively()
            rebuilt_natively = True
    else:
        los_model, gridlock_model = _rebuild_member2_models_natively()
        rebuilt_natively = True

    metrics: dict[str, Any] = {}
    if MEMBER2_METRICS_PATH.exists():
        try:
            metrics = json.loads(MEMBER2_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    elif FALLBACK_METRICS_PATH.exists():
        try:
            metrics = json.loads(FALLBACK_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    if m2_los_exists and m2_grid_exists and not rebuilt_natively:
        los_src = "Member 2 (../models/los_model.pkl)"
        grid_src = "Member 2 (../models/gridlock_model.pkl)"
    elif m2_los_exists and m2_grid_exists and rebuilt_natively:
        los_src = "Member 2 RandomForestRegressor (Native Linux Rebuild)"
        grid_src = "Member 2 RandomForestClassifier (Native Linux Rebuild)"
    else:
        los_src = "Member 3 Native Baseline (Member 1 real data)"
        grid_src = "Member 3 Native Baseline (Member 1 real data)"

    status = {
        "member1_data_loaded": MEMBER1_HOURLY_PATH.exists() and MEMBER1_PATIENT_PATH.exists(),
        "member1_kmeans_loaded": MEMBER1_KMEANS_PATH.exists(),
        "member2_los_loaded": m2_los_exists,
        "member2_gridlock_loaded": m2_grid_exists,
        "using_fallback_models": not (m2_los_exists and m2_grid_exists),
        "rebuilt_natively": rebuilt_natively,
        "los_model_source": los_src,
        "gridlock_model_source": grid_src,
        "metrics": metrics,
    }
    return los_model, gridlock_model, status


def align_features_for_model(model: Any, input_dict: dict[str, Any]) -> pd.DataFrame:
    """Align a feature dictionary to any Member 2 or fallback model's exact expected columns."""
    expected = getattr(model, "feature_names_in_", None)
    cols = list(expected) if expected is not None else list(FEATURE_COLS)

    # Alias map so Member 2's column naming (whether hour or hour_of_day, etc.) always aligns seamlessly
    aliases = {
        "hour": "hour_of_day",
        "hour_of_day": "hour",
        "occupancy_pct": "er_occupancy_pct",
        "er_occupancy_pct": "occupancy_pct",
        "avg_wait_time_min": "avg_ed_duration_min",
        "avg_ed_duration_min": "avg_wait_time_min",
        "cluster_id": "arrival_cluster",
        "arrival_cluster": "cluster_id",
    }

    row: dict[str, Any] = {}
    for col in cols:
        if col in input_dict and pd.notna(input_dict[col]):
            row[col] = input_dict[col]
        elif col in aliases and aliases[col] in input_dict and pd.notna(input_dict[aliases[col]]):
            row[col] = input_dict[aliases[col]]
        elif col == "emergency_count":
            row[col] = round(float(input_dict.get("admissions_count", 0)) * float(input_dict.get("emergency_pct", 0)) / 100.0)
        elif col == "is_emergency":
            row[col] = 1 if float(input_dict.get("emergency_pct", 0)) >= 50.0 else 0
        else:
            row[col] = 0.0

    return pd.DataFrame([row], columns=cols)


def predict_gridlock_probability(model: Any, input_dict: dict[str, Any]) -> tuple[int, float]:
    """Return (predicted_class, probability_of_gridlock_within_4h)."""
    X = align_features_for_model(model, input_dict)
    pred_class = int(model.predict(X)[0])
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        if len(proba) > 1:
            classes = list(getattr(model, "classes_", [0, 1]))
            pos_idx = classes.index(1) if 1 in classes else -1
            prob = float(proba[pos_idx])
        else:
            prob = float(proba[0]) if int(getattr(model, "classes_", [0])[0]) == 1 else 0.0
    else:
        prob = float(pred_class)
    return pred_class, prob


def predict_los_hours(model: Any, input_dict: dict[str, Any]) -> float:
    """Return predicted patient Length of Stay in hours."""
    X = align_features_for_model(model, input_dict)
    pred = float(model.predict(X)[0])
    return max(1.0, pred)