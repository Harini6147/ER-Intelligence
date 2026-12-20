"""Train temporary local fallback models on Member 1's REAL processed datasets.

Saved strictly inside `member3_dashboard/fallback_models/` so Member 1's root `models/`
folder is NEVER modified. As soon as Member 2 commits `models/los_model.pkl` and
`models/gridlock_model.pkl` to the repository root, `src/schema.py` automatically
prioritizes Member 2's models over these fallbacks.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

from src.schema import (
    ER_WING_STRESS_BEDS_DEFAULT,
    FALLBACK_DIR,
    FALLBACK_GRIDLOCK_PATH,
    FALLBACK_LOS_PATH,
    FALLBACK_METRICS_PATH,
    FEATURE_COLS,
    load_member1_hourly,
    load_member1_patients,
)


def train_fallback_on_member1_data(seed: int = 42) -> dict:
    """Train baseline LOS & 4-Hr Gridlock models on Member 1's real processed CSVs."""
    FALLBACK_DIR.mkdir(parents=True, exist_ok=True)

    hourly = load_member1_hourly(er_wing_beds=ER_WING_STRESS_BEDS_DEFAULT)
    patients = load_member1_patients()

    # --- 1. Gridlock 4-Hr Classifier trained on Member 1's real hourly_processed.csv
    #        under the 45-bed ER-wing stress-test threshold (41 real positive hours >90%) ---
    g_df = hourly.copy()
    g_df["occupancy_pct"] = g_df["er_occupancy_pct"]
    g_df["avg_ed_duration_min"] = g_df["avg_ed_duration_min_filled"]

    X_g = g_df[FEATURE_COLS]
    y_g = g_df["gridlock_next_4h_stress"].astype(int)

    Xg_train, Xg_test, yg_train, yg_test = train_test_split(
        X_g, y_g, test_size=0.2, random_state=seed, stratify=y_g
    )
    grid_model = GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.06, max_depth=3, random_state=seed
    )
    grid_model.fit(Xg_train, yg_train)
    g_pred = grid_model.predict(Xg_test)
    g_prob = grid_model.predict_proba(Xg_test)[:, 1]

    # --- 2. LOS Regressor trained on Member 1's real patient_cleaned.csv ---
    # Join each patient's admission hour with hourly context so live dashboard inputs map cleanly
    p_df = patients.copy()
    p_df["admission_hour"] = pd.to_datetime(p_df["aligned_admittime"], errors="coerce").dt.floor("h")
    ctx_cols = ["timestamp", "hour_of_day", "day_of_week", "admissions_count", "emergency_pct", "active_patients", "er_occupancy_pct", "arrival_cluster"]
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

    # Cap extreme ICU outliers (>500h) at 95th percentile for stable baseline demo regression
    y_los_raw = merged["los_hours"].astype(float)
    y_los = np.clip(y_los_raw, 1.0, float(y_los_raw.quantile(0.95)))
    X_l = merged[FEATURE_COLS]

    Xl_train, Xl_test, yl_train, yl_test = train_test_split(X_l, y_los, test_size=0.2, random_state=seed)
    los_model = RandomForestRegressor(n_estimators=120, max_depth=6, random_state=seed)
    los_model.fit(Xl_train, yl_train)
    l_pred = los_model.predict(Xl_test)

    joblib.dump(los_model, FALLBACK_LOS_PATH)
    joblib.dump(grid_model, FALLBACK_GRIDLOCK_PATH)

    metrics = {
        "source": "Member 3 Temporary Fallback (trained on Member 1 real CSVs; auto-replaced when Member 2 pushes models/)",
        "los_model": {
            "algorithm": "RandomForestRegressor (Fallback on patient_cleaned.csv)",
            "rmse_hours": round(float(root_mean_squared_error(yl_test, l_pred)), 2),
            "r2": round(float(r2_score(yl_test, l_pred)), 3),
            "median_los_hours": round(float(y_los_raw.median()), 1),
        },
        "gridlock_model": {
            "algorithm": "GradientBoostingClassifier (Fallback on hourly_processed.csv @ 45-bed ER stress lens)",
            "precision": round(float(precision_score(yg_test, g_pred, zero_division=0)), 3),
            "recall": round(float(recall_score(yg_test, g_pred, zero_division=0)), 3),
            "f1": round(float(f1_score(yg_test, g_pred, zero_division=0)), 3),
            "roc_auc": round(float(roc_auc_score(yg_test, g_prob)), 3),
            "stress_positive_hours": int(y_g.sum()),
        },
    }
    FALLBACK_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = train_fallback_on_member1_data()
    print("Trained fallback models on Member 1 real datasets:")
    print(json.dumps(res, indent=2))
