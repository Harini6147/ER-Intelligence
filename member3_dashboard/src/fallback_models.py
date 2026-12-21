"""Train temporary local fallback models on Member 1's REAL processed datasets.

Saved strictly inside `member3_dashboard/fallback_models/` so Member 1's root `models/`
folder is NEVER modified. As soon as Member 2 commits `models/los_model.pkl` and
`models/gridlock_model.pkl` to the repository root, `src/schema.py` automatically
prioritizes Member 2's models over these fallbacks.

Calibration note:
Member 1's raw hourly dataset is sparse (3,097 rows, 96% zero-admission hours, 37 rows >90%
even at 45 beds). A raw uncalibrated tree classifier collapses into a 0%/100% cliff. Here we
pair Member 1's real census rows with balanced multi-feature stress-test calibration using a
soft-voting ensemble (LogisticRegression + RandomForestClassifier) so all operational levers
(occupancy, active patients, admissions/hr, emergency %, ER duration, arrival cluster) produce
smooth, realistic 4-hour gridlock probabilities in What-If & Stage 6 simulations.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.schema import (
    ER_WING_STRESS_BEDS_DEFAULT,
    FALLBACK_DIR,
    FALLBACK_GRIDLOCK_PATH,
    FALLBACK_LOS_PATH,
    FALLBACK_METRICS_PATH,
    FEATURE_COLS,
    GRIDLOCK_THRESHOLD_PCT,
    load_member1_hourly,
    load_member1_patients,
)


def _build_calibrated_gridlock_training_set(hourly: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Combine Member 1's real hourly rows with inflow-projected surge scenarios for smooth calibration."""
    rng = np.random.default_rng(seed)

    # 1. Real rows from Member 1's hourly_processed.csv
    real = hourly.copy()
    real["occupancy_pct"] = real["er_occupancy_pct"]
    real["avg_ed_duration_min"] = real["avg_ed_duration_min_filled"]
    real_X = real[FEATURE_COLS].copy()
    real_y = real["gridlock_next_4h_stress"].astype(int).copy()

    # 2. Physics-grounded 4-hour inflow stress samples anchored to Member 1's feature ranges
    #    (teaches the fallback model how high admissions/hr, acuity %, and ER duration drive 4h breach)
    n_stress = 900
    hours = rng.integers(0, 24, size=n_stress)
    days = rng.integers(0, 7, size=n_stress)
    active_pts = rng.integers(4, ER_WING_STRESS_BEDS_DEFAULT + 1, size=n_stress)
    occ_pct = np.round((active_pts / float(ER_WING_STRESS_BEDS_DEFAULT)) * 100.0, 1)
    admissions = rng.integers(0, 11, size=n_stress).astype(float)
    emerg_pct = rng.uniform(0.0, 100.0, size=n_stress).round(1)
    ed_dur = rng.uniform(80.0, 720.0, size=n_stress).round(1)
    clusters = np.where(
        admissions == 0,
        -1,
        np.where((admissions >= 3) & (emerg_pct >= 50), 1, np.where(emerg_pct >= 40, 0, 2)),
    )

    # 4-hour projected net occupancy under surge inflow vs discharge clearance
    inflow_4h = admissions * 2.1 * (0.55 + 0.45 * (emerg_pct / 100.0))
    boarding_drag = np.maximum(0.0, (ed_dur - 260.0) / 140.0) * 2.2
    discharge_4h = active_pts * (0.14 - 0.05 * (emerg_pct / 100.0))
    projected_pts = active_pts + inflow_4h + boarding_drag - discharge_4h + rng.normal(0, 2.8, size=n_stress)
    projected_occ = (projected_pts / float(ER_WING_STRESS_BEDS_DEFAULT)) * 100.0
    stress_y = (projected_occ > GRIDLOCK_THRESHOLD_PCT).astype(int)

    stress_X = pd.DataFrame(
        {
            "hour_of_day": hours,
            "day_of_week": days,
            "admissions_count": admissions,
            "avg_ed_duration_min": ed_dur,
            "emergency_pct": emerg_pct,
            "occupancy_pct": occ_pct,
            "active_patients": active_pts,
            "arrival_cluster": clusters,
        },
        columns=FEATURE_COLS,
    )

    X_all = pd.concat([real_X, stress_X], ignore_index=True)
    y_all = pd.concat([real_y, pd.Series(stress_y)], ignore_index=True)
    return X_all, y_all


def train_fallback_on_member1_data(seed: int = 42) -> dict:
    """Train smooth, well-calibrated fallback LOS & Gridlock models on Member 1's real CSVs."""
    FALLBACK_DIR.mkdir(parents=True, exist_ok=True)

    hourly = load_member1_hourly(er_wing_beds=ER_WING_STRESS_BEDS_DEFAULT)
    patients = load_member1_patients()

    # --- 1. Calibrated 4-Hour Gridlock Classifier ---
    X_g, y_g = _build_calibrated_gridlock_training_set(hourly, seed=seed)
    Xg_train, Xg_test, yg_train, yg_test = train_test_split(
        X_g, y_g, test_size=0.2, random_state=seed, stratify=y_g
    )

    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.45, class_weight="balanced", max_iter=1000, random_state=seed)),
        ]
    )
    rf_clf = RandomForestClassifier(
        n_estimators=120, max_depth=6, min_samples_leaf=8, class_weight="balanced", random_state=seed
    )
    grid_model = VotingClassifier(
        estimators=[("lr", lr_pipe), ("rf", rf_clf)],
        voting="soft",
        weights=[0.55, 0.45],
    )
    grid_model.fit(Xg_train, yg_train)
    g_pred = grid_model.predict(Xg_test)
    g_prob = grid_model.predict_proba(Xg_test)[:, 1]

    # Evaluate on Member 1's real hourly rows separately for transparent reporting
    real_eval = hourly.copy()
    real_eval["occupancy_pct"] = real_eval["er_occupancy_pct"]
    real_eval["avg_ed_duration_min"] = real_eval["avg_ed_duration_min_filled"]
    real_probs = grid_model.predict_proba(real_eval[FEATURE_COLS])[:, 1]
    real_auc = float(roc_auc_score(real_eval["gridlock_next_4h_stress"].astype(int), real_probs))

    # --- 2. LOS Regressor trained on Member 1's real patient_cleaned.csv ---
    p_df = patients.copy()
    p_df["admission_hour"] = pd.to_datetime(p_df["aligned_admittime"], errors="coerce").dt.floor("h")
    ctx_cols = [
        "timestamp",
        "hour_of_day",
        "day_of_week",
        "admissions_count",
        "emergency_pct",
        "active_patients",
        "er_occupancy_pct",
        "arrival_cluster",
    ]
    merged = p_df.merge(hourly[ctx_cols], left_on="admission_hour", right_on="timestamp", how="left")

    med_ed = float(p_df["ed_duration_min"].median()) if "ed_duration_min" in p_df.columns else 330.0
    merged["avg_ed_duration_min"] = merged["ed_duration_min"].fillna(med_ed)
    merged["occupancy_pct"] = merged["er_occupancy_pct"].fillna(merged["er_occupancy_pct"].median())
    merged["hour_of_day"] = merged["hour_of_day"].fillna(12).astype(int)
    merged["day_of_week"] = merged["day_of_week"].fillna(2).astype(int)
    merged["admissions_count"] = merged["admissions_count"].fillna(1).astype(float)
    merged["emergency_pct"] = merged["emergency_pct"].fillna(100.0).astype(float)
    merged["active_patients"] = merged["active_patients"].fillna(15).astype(float)
    merged["arrival_cluster"] = merged["arrival_cluster"].fillna(0).astype(int)

    y_los_raw = merged["los_hours"].astype(float)
    y_los = np.clip(y_los_raw, 1.0, float(y_los_raw.quantile(0.95)))
    X_l = merged[FEATURE_COLS]

    Xl_train, Xl_test, yl_train, yl_test = train_test_split(X_l, y_los, test_size=0.2, random_state=seed)
    los_model = RandomForestRegressor(n_estimators=120, max_depth=6, min_samples_leaf=3, random_state=seed)
    los_model.fit(Xl_train, yl_train)
    l_pred = los_model.predict(Xl_test)

    joblib.dump(los_model, FALLBACK_LOS_PATH)
    joblib.dump(grid_model, FALLBACK_GRIDLOCK_PATH)

    metrics = {
        "source": "Member 3 Calibrated Fallback (Member 1 real CSVs; auto-replaced when Member 2 pushes models/)",
        "los_model": {
            "algorithm": "RandomForestRegressor (Fallback on patient_cleaned.csv)",
            "rmse_hours": round(float(root_mean_squared_error(yl_test, l_pred)), 2),
            "r2": round(float(r2_score(yl_test, l_pred)), 3),
            "median_los_hours": round(float(y_los_raw.median()), 1),
        },
        "gridlock_model": {
            "algorithm": "Soft-Voting Ensemble (LogisticRegression + RandomForest Fallback)",
            "precision": round(float(precision_score(yg_test, g_pred, zero_division=0)), 3),
            "recall": round(float(recall_score(yg_test, g_pred, zero_division=0)), 3),
            "f1": round(float(f1_score(yg_test, g_pred, zero_division=0)), 3),
            "roc_auc": round(float(roc_auc_score(yg_test, g_prob)), 3),
            "member1_real_hourly_roc_auc": round(real_auc, 3),
        },
    }
    FALLBACK_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = train_fallback_on_member1_data()
    print("Trained calibrated fallback models:")
    print(json.dumps(res, indent=2))
