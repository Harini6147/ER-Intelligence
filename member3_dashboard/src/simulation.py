"""Six-stage step-by-step ER Bed-Gridlock simulation engine wired to Member 1's real datasets.

Every stage selects an authentic hourly timestamp from Member 1's `hourly_processed.csv`,
queries the REAL patients active at that exact timestamp from `patient_cleaned.csv`, and
runs live inference through Member 2's models (or local real-data fallback models).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.schema import (
    CLUSTER_LABELS,
    DAY_NAMES,
    ER_WING_STRESS_BEDS_DEFAULT,
    FEATURE_COLS,
    GRIDLOCK_THRESHOLD_PCT,
    predict_gridlock_probability,
    predict_los_hours,
)


@dataclass(frozen=True)
class StageMeta:
    stage: int
    title: str
    badge: str
    accent: str
    visual_focus: str
    narrative: str


STAGE_DEFS: dict[int, StageMeta] = {
    1: StageMeta(
        stage=1,
        title="Baseline Normal Operations",
        badge="STABLE",
        accent="#22c55e",
        visual_focus="Real patient cards & green ER bed grid",
        narrative=(
            "Steady hospital flow from Member 1's processed census. Plenty of open ER bays "
            "remain available and patient throughput is stable."
        ),
    ),
    2: StageMeta(
        stage=2,
        title="Incoming Arrival Wave",
        badge="RISING VOLUME",
        accent="#38bdf8",
        visual_focus="Incoming patients & arrival trend graph",
        narrative=(
            "Active patient census climbs as new emergency arrivals accumulate faster than "
            "discharges, tightening open bed headroom."
        ),
    ),
    3: StageMeta(
        stage=3,
        title="Emergency / Trauma Surge Detected",
        badge="TRAUMA SURGE",
        accent="#f97316",
        visual_focus="Trauma surge highlighted in orange",
        narrative=(
            "Member 1's K-Means Cluster 1 (multi-admission emergency burst) activates. "
            "High-acuity arrivals spike and ER registration-to-exit duration lengthens."
        ),
    ),
    4: StageMeta(
        stage=4,
        title="ML 4-Hour Gridlock Forecast",
        badge="FORECAST ALERT",
        accent="#f59e0b",
        visual_focus="ML prediction probability & four-hour forecast",
        narrative=(
            "Before occupancy breaches 90%, the ML classifier evaluates census momentum, "
            "arrivals, and cluster regime to warn of impending 4-hour gridlock."
        ),
    ),
    5: StageMeta(
        stage=5,
        title="Code Blue — Critical ER Gridlock",
        badge="CODE BLUE",
        accent="#ef4444",
        visual_focus="Red gridlock warning & occupied-bed visualization",
        narrative=(
            "Real active census reaches peak saturation (up to 45 concurrent patients), "
            "breaching the 90% Code Blue ER-wing capacity threshold."
        ),
    ),
    6: StageMeta(
        stage=6,
        title="What-If Intervention (Recovery Scenario)",
        badge="REDUCED",
        accent="#10b981",
        visual_focus="Before/after comparison of capacity intervention",
        narrative=(
            "The operator tests opening overflow ER beds and expediting discharge turnover "
            "to observe the simulated drop in occupancy and 4-hour gridlock risk."
        ),
    ),
}


def _pick_closest_row(
    df: pd.DataFrame,
    mask: pd.Series,
    target_occ: float,
    prefer_admissions: bool = False,
) -> int:
    subset = df[mask]
    if subset.empty:
        subset = df[df["active_patients"] > 0] if (df["active_patients"] > 0).any() else df

    score = (subset["er_occupancy_pct"] - target_occ).abs()
    if prefer_admissions:
        score = score - 3.5 * subset["admissions_count"]

    valid = subset.index[(subset.index >= 12) & (subset.index <= len(df) - 5)]
    if len(valid) > 0:
        score = score.loc[valid]
    return int(score.idxmin())


def select_stage_indices(df: pd.DataFrame) -> dict[int, int]:
    """Select 6 distinct, chronologically escalating real timestamps from Member 1's hourly_processed.csv."""
    if df.empty:
        return {i: 0 for i in range(1, 7)}

    peak_occ = float(df["er_occupancy_pct"].max())
    scale = min(1.0, peak_occ / 95.0) if peak_occ > 0 else 1.0

    # Stage 1: Stable baseline — strictly Steady/Elective (Cluster 2) or Quiet (-1), never Trauma Surge
    m1 = (df["arrival_cluster"] == 2) & (df["er_occupancy_pct"].between(35 * scale, 65 * scale))
    if not m1.any():
        m1 = df["arrival_cluster"].isin([2, -1]) & (df["er_occupancy_pct"].between(35 * scale, 62 * scale))

    # Stage 2: Rising Volume — Seasonal / Emergency Wave (Cluster 0) climbing toward 73%
    m2 = (df["arrival_cluster"] == 0) & (df["er_occupancy_pct"].between(65 * scale, 78 * scale))
    if not m2.any():
        m2 = (df["admissions_count"] >= 1) & (df["er_occupancy_pct"].between(62 * scale, 80 * scale))

    # Stage 4 (picked before Stage 3 so Stage 3 stays distinct!): Pre-breach hour (<=90% occ, breaches >90% in next 4h)
    m4 = (df["gridlock_next_4h_stress"] == 1) & (df["er_occupancy_pct"] <= GRIDLOCK_THRESHOLD_PCT)
    if not m4.any():
        m4 = df["er_occupancy_pct"].between(82 * scale, 90 * scale)
    idx4 = _pick_closest_row(df, m4, target_occ=87.5 * scale, prefer_admissions=True)

    # Stage 3: Distinct Trauma Surge (Cluster 1) escalating into the danger zone (excluding idx4)
    m3 = (df["arrival_cluster"] == 1) & (df.index != idx4) & (df["er_occupancy_pct"] >= 60 * scale)
    if not m3.any():
        m3 = (df["arrival_cluster"] == 1) & (df.index != idx4)
    idx3 = _pick_closest_row(df, m3, target_occ=78.0 * scale, prefer_admissions=True)

    # Stage 5: Peak Code Blue breach (>90% occ) preferring an hour with active emergency admissions
    m5 = (df["er_occupancy_pct"] >= max(GRIDLOCK_THRESHOLD_PCT, peak_occ * 0.94)) & (df["admissions_count"] > 0)
    if not m5.any():
        m5 = df["er_occupancy_pct"] >= max(GRIDLOCK_THRESHOLD_PCT, peak_occ * 0.94)
    if not m5.any():
        m5 = df["active_patients"] == df["active_patients"].max()

    idx1 = _pick_closest_row(df, m1, target_occ=54.0 * scale, prefer_admissions=False)
    idx2 = _pick_closest_row(df, m2, target_occ=73.0 * scale, prefer_admissions=True)
    idx5 = _pick_closest_row(df, m5, target_occ=peak_occ, prefer_admissions=True)

    return {1: idx1, 2: idx2, 3: idx3, 4: idx4, 5: idx5, 6: idx5}


def explain_stage_prediction(
    row_dict: dict[str, Any],
    df: pd.DataFrame,
    gridlock_model: Any,
) -> list[str]:
    normal_df = df[(df["active_patients"] > 0) & (df["gridlock_next_4h_stress"] == 0)]
    if normal_df.empty:
        normal_df = df

    estimator = gridlock_model.steps[-1][1] if hasattr(gridlock_model, "steps") else gridlock_model
    feat_names = list(getattr(gridlock_model, "feature_names_in_", FEATURE_COLS))
    importances: dict[str, float] = {}
    if hasattr(estimator, "feature_importances_"):
        w = np.asarray(estimator.feature_importances_, dtype=float)
        if len(w) == len(feat_names):
            importances = dict(zip(feat_names, w))
    elif hasattr(estimator, "estimators_"):
        sub_w = []
        for sub in estimator.estimators_:
            leaf = sub.steps[-1][1] if hasattr(sub, "steps") else sub
            if hasattr(leaf, "feature_importances_"):
                w = np.asarray(leaf.feature_importances_, dtype=float)
            elif hasattr(leaf, "coef_"):
                w = np.abs(np.asarray(leaf.coef_, dtype=float)).ravel()
            else:
                w = None
            if w is not None and len(w) == len(feat_names) and w.sum() > 0:
                sub_w.append(w / w.sum())
        if sub_w:
            importances = dict(zip(feat_names, np.mean(sub_w, axis=0)))

    checks = [
        ("er_occupancy_pct", "er_occupancy_pct", "%", "ER occupancy"),
        ("active_patients", "active_patients", " pts", "Concurrent active patients"),
        ("admissions_count", "admissions_count", "/hr", "Hourly admissions"),
        ("avg_ed_duration_min", "avg_ed_duration_min_filled", " min", "Avg ER duration"),
    ]
    ranked: list[tuple[float, str]] = []
    for key_in, key_df, unit, label in checks:
        if key_df not in normal_df.columns:
            continue
        cur = float(row_dict.get(key_in, 0.0))
        base = float(normal_df[key_df].mean())
        std = max(float(normal_df[key_df].std()), 1.0)
        z = (cur - base) / std
        weight = importances.get(key_in, importances.get("occupancy_pct", 0.2))
        direction = "above" if cur >= base else "below"
        ranked.append((abs(z) * (0.5 + weight), f"**{label}** is **{cur:.1f}{unit}** ({abs(cur - base):.1f}{unit} {direction} active avg of {base:.1f}{unit})"))

    ranked.sort(key=lambda item: item[0], reverse=True)
    reasons = [m for _, m in ranked[:3]]
    reasons.append(f"**Member 1 K-Means Cluster**: **{row_dict.get('cluster_label', 'Active Flow')}**")
    return reasons


def build_bed_grid_state(
    occupancy_pct: float,
    emergency_pct: float,
    total_beds: int = ER_WING_STRESS_BEDS_DEFAULT,
    extra_beds: int = 0,
    stage: int = 1,
    active_patients: int | None = None,
) -> list[dict[str, Any]]:
    effective_total = total_beds + extra_beds
    if active_patients is not None:
        occupied_count = min(effective_total, max(0, int(active_patients)))
    else:
        occupied_count = min(effective_total, max(0, int(round(effective_total * (occupancy_pct / 100.0)))))

    eff_emerg = max(emergency_pct, 55.0 if stage >= 3 else 30.0)
    if stage >= 5 or occupancy_pct >= GRIDLOCK_THRESHOLD_PCT:
        crit_ratio = np.clip(eff_emerg / 120.0, 0.25, 0.50)
    elif stage == 3:
        crit_ratio = np.clip(eff_emerg / 135.0, 0.20, 0.42)
    else:
        crit_ratio = np.clip(eff_emerg / 220.0, 0.08, 0.22)

    critical_count = int(round(occupied_count * crit_ratio))
    high_acuity_count = int(round(occupied_count * (0.28 if stage in (3, 4, 5) else 0.16)))
    if critical_count + high_acuity_count > occupied_count:
        high_acuity_count = max(0, occupied_count - critical_count)
    standard_occupied = max(0, occupied_count - critical_count - high_acuity_count)

    slots: list[dict[str, Any]] = []
    for idx in range(effective_total):
        is_overflow = idx >= total_beds
        bay_id = f"OV-{idx - total_beds + 1:02d}" if is_overflow else f"ER-{idx + 1:02d}"
        if idx < critical_count:
            status = "Critical"
        elif idx < critical_count + high_acuity_count:
            status = "High-Acuity"
        elif idx < critical_count + high_acuity_count + standard_occupied:
            status = "Occupied"
        else:
            status = "Overflow Open" if is_overflow else "Available"
        slots.append({"bed_id": bay_id, "status": status, "is_overflow": is_overflow})
    return slots


def build_real_patient_activity(
    patients_df: pd.DataFrame,
    timestamp: pd.Timestamp | None,
    stage: int,
    max_cards: int = 8,
) -> tuple[list[dict[str, Any]], bool]:
    """Build Patient Activity cards directly from Member 1's real `patient_cleaned.csv`.

    Returns (cards_list, is_real_data).
    """
    if patients_df is None or patients_df.empty:
        return [], False

    active = pd.DataFrame()
    if timestamp is not None and pd.notna(timestamp) and "aligned_admittime" in patients_df.columns:
        active = patients_df[
            (patients_df["aligned_admittime"] <= timestamp) & (patients_df["aligned_dischtime"] > timestamp)
        ].copy()

    if len(active) < 4:
        active = patients_df.head(max_cards).copy()

    # Order so higher-acuity emergency admissions surface at the top during surge/code-blue stages
    active["_sort_emerg"] = (active["admission_type"] == "EMERGENCY").astype(int)
    active["_sort_exp"] = active.get("hospital_expire_flag", pd.Series(0, index=active.index)).fillna(0)
    active["_sort_ed"] = active.get("ed_duration_min", pd.Series(0, index=active.index)).fillna(0)
    if stage in (3, 4, 5):
        active = active.sort_values(["_sort_emerg", "_sort_exp", "_sort_ed"], ascending=False)
    else:
        active = active.sort_values(["_sort_emerg", "_sort_ed"], ascending=[True, False])

    cards: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(active.head(max_cards).iterrows(), start=1):
        subj = int(row["subject_id"])
        adm_type = str(row.get("admission_type", "EMERGENCY")).upper()
        diag = str(row.get("diagnosis", "Acute Evaluation")).title()
        if len(diag) > 26:
            diag = diag[:24].rstrip() + "…"
        ed_min = row.get("ed_duration_min", np.nan)
        los_h = float(row.get("los_hours", 0.0))

        # Derive operational acuity tier strictly from real admission_type & ED duration / outcome flag
        if adm_type == "EMERGENCY" and (int(row.get("hospital_expire_flag", 0)) == 1 or (pd.notna(ed_min) and float(ed_min) >= 420)):
            acuity = "Critical"
        elif adm_type == "EMERGENCY":
            acuity = "High"
        elif adm_type == "URGENT":
            acuity = "Moderate"
        else:
            acuity = "Low"

        if stage == 6 and idx <= 3:
            slot = f"OV-{idx:02d}"
            status = f"Overflow Bay · {diag}"
        elif stage == 5 and idx in (2, 4, 6):
            slot = f"Queue 0{idx // 2}"
            status = f"Boarding Wait · {diag}"
        elif stage == 2 and idx in (2, 5):
            slot = f"Queue 0{1 if idx == 2 else 2}"
            status = f"Triage Queue · {diag}"
        else:
            slot = f"ER-{idx:02d}"
            status = f"{adm_type.title()} · {diag}"

        ed_text = f"ED dur: {float(ed_min):.0f}m" if pd.notna(ed_min) else f"LOS: {los_h:.0f}h"
        cards.append(
            {
                "patient_id": f"PT-{subj}",
                "slot": slot,
                "acuity": acuity,
                "status": status,
                "context": f"{ed_text} · HADM #{int(row.get('hadm_id', 0))}",
            }
        )
    return cards, True


def get_stage_snapshot(
    df: pd.DataFrame,
    patients_df: pd.DataFrame,
    los_model: Any,
    gridlock_model: Any,
    stage: int,
    total_beds: int = ER_WING_STRESS_BEDS_DEFAULT,
    extra_beds: int = 10,
    wait_reduction_pct: int = 20,
) -> dict[str, Any]:
    """Compute the full operational, ML, bed-grid, and real-patient snapshot for Stages 1–6."""
    stage = max(1, min(6, int(stage)))
    stage_indices = select_stage_indices(df)
    row_idx = stage_indices[stage]
    raw_row = df.iloc[row_idx].to_dict()

    start_idx = max(0, row_idx - 11)
    history_df = df.iloc[start_idx : row_idx + 1].copy()
    future_df = df.iloc[row_idx : min(len(df), row_idx + 5)].copy()

    active_pts = int(raw_row["active_patients"])
    occ_pct = round(min(100.0, (active_pts / max(total_beds, 1)) * 100.0), 1)
    avail_beds = max(0, total_beds - active_pts)

    base_input = {
        "hour_of_day": int(raw_row["hour_of_day"]),
        "hour": int(raw_row["hour_of_day"]),
        "day_of_week": int(raw_row["day_of_week"]),
        "admissions_count": float(raw_row["admissions_count"]),
        "avg_ed_duration_min": float(raw_row["avg_ed_duration_min_filled"]),
        "avg_wait_time_min": float(raw_row["avg_ed_duration_min_filled"]),
        "emergency_pct": float(raw_row["emergency_pct"]),
        "occupancy_pct": occ_pct,
        "er_occupancy_pct": occ_pct,
        "active_patients": active_pts,
        "arrival_cluster": int(raw_row["arrival_cluster"]),
        "cluster_id": int(raw_row["arrival_cluster"]),
        "cluster_label": str(raw_row["cluster_label"]),
        "available_beds": avail_beds,
    }
    base_class, base_prob = predict_gridlock_probability(gridlock_model, base_input)
    base_los = predict_los_hours(los_model, base_input)

    before_metrics = {
        "er_occupancy_pct": occ_pct,
        "occupancy_pct_135": round(float(raw_row.get("occupancy_pct_135", occ_pct)), 1),
        "available_beds": avail_beds,
        "total_beds": total_beds,
        "active_patients": active_pts,
        "avg_wait_time_min": round(base_input["avg_ed_duration_min"], 1),
        "gridlock_prob": base_prob,
        "gridlock_class": base_class,
        "predicted_los": round(base_los, 1),
        "cluster_label": base_input["cluster_label"],
    }

    if stage == 6:
        new_total = total_beds + extra_beds
        new_occ = round(min(100.0, (active_pts / max(new_total, 1)) * 100.0), 1)
        new_avail = max(0, new_total - active_pts)
        new_ed = round(base_input["avg_ed_duration_min"] * (1.0 - wait_reduction_pct / 100.0), 1)

        intervened = dict(base_input)
        intervened["occupancy_pct"] = new_occ
        intervened["er_occupancy_pct"] = new_occ
        intervened["available_beds"] = new_avail
        intervened["avg_ed_duration_min"] = new_ed
        intervened["avg_wait_time_min"] = new_ed
        # Scale effective load down proportionally for model re-evaluation under expanded capacity
        intervened["active_patients"] = int(round(active_pts * (total_beds / float(new_total))))
        intervened["cluster_label"] = "Recovery Scenario (Intervention)"

        after_class, after_prob = predict_gridlock_probability(gridlock_model, intervened)
        after_los = predict_los_hours(los_model, intervened)

        current_input = intervened
        current_metrics = {
            "er_occupancy_pct": new_occ,
            "occupancy_pct_135": before_metrics["occupancy_pct_135"],
            "available_beds": new_avail,
            "total_beds": new_total,
            "active_patients": active_pts,
            "avg_wait_time_min": new_ed,
            "gridlock_prob": after_prob,
            "gridlock_class": after_class,
            "predicted_los": round(after_los, 1),
            "cluster_label": "Recovery Scenario (Intervention)",
        }
        applied_extra = extra_beds
    else:
        current_input = base_input
        current_metrics = before_metrics
        applied_extra = 0

    bed_slots = build_bed_grid_state(
        occupancy_pct=current_metrics["er_occupancy_pct"],
        emergency_pct=current_input["emergency_pct"],
        total_beds=total_beds,
        extra_beds=applied_extra,
        stage=stage,
        active_patients=current_metrics["active_patients"],
    )

    ts = pd.to_datetime(raw_row.get("timestamp", pd.NaT), errors="coerce")
    patient_cards, is_real_patients = build_real_patient_activity(patients_df, ts, stage=stage)
    reasons = explain_stage_prediction(current_input, df, gridlock_model)
    ts_str = ts.strftime("%a %b %d, %Y %H:%M") if pd.notna(ts) else f"{DAY_NAMES[current_input['day_of_week'] % 7]} {current_input['hour']:02d}:00"

    return {
        "meta": STAGE_DEFS[stage],
        "row_index": row_idx,
        "timestamp_label": ts_str,
        "input_features": current_input,
        "metrics": current_metrics,
        "before_metrics": before_metrics,
        "history_df": history_df,
        "future_df": future_df,
        "bed_slots": bed_slots,
        "patient_cards": patient_cards,
        "is_real_patients": is_real_patients,
        "reasons": reasons,
        "extra_beds": applied_extra,
        "wait_reduction_pct": wait_reduction_pct if stage == 6 else 0,
    }
