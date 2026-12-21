"""Hospital Code Blue & ER Bed-Gridlock Prediction System — High-Tech Command Cockpit.

Member 3 — Analytics, Visualization & UI Lead
Lives in `member3_dashboard/` without modifying any Member 1 files in the shared repo.
Directly consumes:
- Member 1's `../data/processed/hourly_processed.csv` & `../data/processed/patient_cleaned.csv`
- Member 2's `../models/los_model.pkl` & `../models/gridlock_model.pkl` (auto-detected when pushed;
  uses local real-data fallback models inside `member3_dashboard/fallback_models/` until then).
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

# Ensure member3_dashboard/src is resolved before repo-root src/ when launched from repo root (e.g. Streamlit Cloud)
_DASHBOARD_DIR = str(Path(__file__).resolve().parent)
if _DASHBOARD_DIR in sys.path:
    sys.path.remove(_DASHBOARD_DIR)
sys.path.insert(0, _DASHBOARD_DIR)

import streamlit as st

from src.bottleneck_eda import (
    cluster_summary_table,
    compute_bottleneck_kpis,
    plot_bottleneck_scatter,
    plot_cluster_gridlock_rates,
    plot_cluster_wait_time,
    plot_feature_importance,
    plot_gridlock_gauge,
    plot_live_risk_comparison,
    plot_occupancy_timeline,
    plot_peak_hour_heatmap,
    plot_top_diagnoses,
)
from src.schema import (
    CLUSTER_LABELS,
    DAY_NAMES,
    ER_WING_STRESS_BEDS_DEFAULT,
    FEATURE_COLS,
    HOSPITAL_WIDE_BEDS_M1,
    SIMULATION_DISCLAIMER,
    load_member1_hourly,
    load_member1_patients,
    predict_gridlock_probability,
    predict_los_hours,
    resolve_models,
)
from src.simulation import STAGE_DEFS, get_stage_snapshot
from src.visualization import (
    plot_arrival_trend,
    plot_er_occupancy_trend_cockpit,
    plot_four_hour_forecast,
    plot_intervention_comparison,
    render_bed_grid_html,
    render_circular_risk_ring_html,
    render_isometric_er_ward_svg,
    render_key_insights_html,
    render_patient_cards_html,
    render_patient_flow_pipeline_html,
    render_patient_table_html,
    render_sidebar_hospital_svg,
    render_svg_bed_grid_html,
)

st.set_page_config(
    page_title="Hospital Code Blue & ER Bed-Gridlock Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    ("Dashboard", "🏠  Dashboard"),
    ("Simulation", "▶️  Simulation"),
    ("Analytics", "📊  Analytics"),
    ("Patient Activity", "👥  Patient Activity"),
    ("Bottleneck Analysis", "⚠️  Bottleneck Analysis"),
    ("What-If Scenario", "🎛️  What-If Scenario"),
    ("About", "ℹ️  About"),
]
NAV_KEYS = [k for k, _ in NAV_ITEMS]
NAV_LABELS = dict(NAV_ITEMS)


@st.cache_resource(show_spinner=False)
def _load_models():
    return resolve_models()


@st.cache_data(show_spinner=False)
def _load_data(er_wing_beds: int):
    hourly = load_member1_hourly(er_wing_beds=er_wing_beds)
    patients = load_member1_patients()
    return hourly, patients


def _init_session_state() -> None:
    defaults = {
        "nav_page": "Dashboard",
        "sim_stage": 4,  # Opens on Stage 4 (Pre-Breach Trauma Surge: 86.7% occ, 85% 4-Hr ML Risk -> breaches 93% in 2h!)
        "total_beds": ER_WING_STRESS_BEDS_DEFAULT,
        "stage6_extra_beds": 10,
        "stage6_wait_reduction": 20,
        "manual_hour": 18,
        "manual_day": 4,
        "manual_admissions": 2,
        "manual_active_pts": 41,
        "manual_emerg": 100.0,
        "manual_ed_dur": 410.0,
        "manual_cluster": 1,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _set_stage(new_stage: int) -> None:
    st.session_state["sim_stage"] = max(1, min(6, int(new_stage)))


def _apply_intervention() -> None:
    st.session_state["sim_stage"] = 6


def _inject_cockpit_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 18% 8%, rgba(14, 165, 233, 0.16), transparent 36%),
                radial-gradient(circle at 82% 14%, rgba(20, 184, 166, 0.13), transparent 34%),
                radial-gradient(circle at 50% 92%, rgba(56, 189, 248, 0.08), transparent 45%),
                linear-gradient(165deg, #040b18 0%, #071529 48%, #040c1a 100%);
            color: #f1f5f9;
        }
        header[data-testid="stHeader"] { background: transparent; }
        .block-container {
            padding-top: 1.05rem;
            padding-bottom: 2rem;
            padding-left: 1.6rem;
            padding-right: 1.6rem;
            max-width: 100%;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #050f22 0%, #040c1a 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.22);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 4px; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.52rem 0.85rem;
            margin: 0;
            transition: all 0.18s ease;
            cursor: pointer;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(56, 189, 248, 0.10);
            border-color: rgba(56, 189, 248, 0.25);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(20, 184, 166, 0.34) 0%, rgba(14, 165, 233, 0.14) 100%);
            border: 1px solid rgba(45, 212, 191, 0.55);
            box-shadow: 0 0 16px rgba(20, 184, 166, 0.22);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child { display: none; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label p {
            font-size: 0.9rem;
            font-weight: 600;
            color: #e2e8f0;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #06b6d4 0%, #14b8a6 100%);
            color: #03131d;
            font-weight: 800;
            border: 1px solid rgba(94, 234, 212, 0.65);
            border-radius: 999px;
            box-shadow: 0 0 18px rgba(20, 184, 166, 0.38);
            transition: all 0.18s ease;
        }
        .stButton > button[kind="primary"]:hover {
            box-shadow: 0 0 24px rgba(34, 211, 238, 0.62);
            transform: translateY(-1px);
            color: #021018;
        }
        .stButton > button[kind="secondary"] {
            background: rgba(11, 26, 49, 0.85);
            color: #cbd5e1;
            font-weight: 600;
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 999px;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: rgba(56, 189, 248, 0.72);
            color: #f8fafc;
            background: rgba(14, 37, 68, 0.95);
        }
        .cockpit-panel,
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(160deg, rgba(10, 26, 52, 0.88) 0%, rgba(6, 16, 33, 0.94) 100%) !important;
            border: 1px solid rgba(56, 189, 248, 0.28) !important;
            border-radius: 16px !important;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(125, 211, 252, 0.12) !important;
            backdrop-filter: blur(12px);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div { padding: 0.2rem 0.25rem; }
        .top-header-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
            padding: 0.45rem 0.2rem 0.85rem 0.2rem;
            border-bottom: 1px solid rgba(56, 189, 248, 0.18);
            margin-bottom: 0.95rem;
        }
        .neon-kpi {
            background: linear-gradient(155deg, rgba(11, 29, 57, 0.9) 0%, rgba(6, 17, 36, 0.95) 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 15px;
            padding: 0.88rem 1.05rem 0.82rem 1.05rem;
            box-shadow: 0 6px 22px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(125, 211, 252, 0.12);
        }
        .neon-kpi-top { display: flex; align-items: center; gap: 12px; }
        .neon-kpi-label { font-size: 0.78rem; color: #94a3b8; font-weight: 600; margin-bottom: 1px; }
        .neon-kpi-val-row { display: flex; align-items: baseline; gap: 9px; flex-wrap: wrap; }
        .neon-kpi-val { font-size: 1.58rem; font-weight: 800; color: #f8fafc; line-height: 1.1; }
        .neon-kpi-delta { font-size: 0.75rem; font-weight: 700; }
        .neon-bar-track {
            height: 6px;
            width: 100%;
            background: rgba(148, 163, 184, 0.16);
            border-radius: 999px;
            margin-top: 0.65rem;
            overflow: hidden;
        }
        .neon-bar-fill { height: 100%; border-radius: 999px; }
        .surge-callout {
            border-radius: 10px;
            padding: 0.62rem 0.9rem;
            margin-bottom: 0.75rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .disclaimer-footer {
            margin-top: 1.15rem;
            padding: 0.72rem 1rem;
            border-radius: 10px;
            background: rgba(7, 18, 36, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-left: 3px solid #22d3ee;
            font-size: 0.78rem;
            color: #94a3b8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_top_header(model_status: dict) -> None:
    now_str = datetime.now().strftime("%b %d, %Y  |  %H:%M")
    status_label = (
        "Member 1 Data • Local Fallback ML"
        if model_status["using_fallback_models"]
        else "Member 1 Data • Member 2 ML Active"
    )
    shield_svg = (
        '<svg width="38" height="42" viewBox="0 0 40 44" fill="none" style="flex-shrink:0;'
        'filter:drop-shadow(0 0 10px rgba(34,211,238,0.65));">'
        '<path d="M20 2L36 8.5V20.5C36 31.2 29.1 39.2 20 42C10.9 39.2 4 31.2 4 20.5V8.5L20 2Z" '
        'fill="rgba(14,165,233,0.22)" stroke="#22d3ee" stroke-width="2.2"/>'
        '<rect x="17" y="12" width="6" height="18" rx="1.5" fill="#f8fafc"/>'
        '<rect x="11" y="18" width="18" height="6" rx="1.5" fill="#f8fafc"/></svg>'
    )
    ecg_svg = (
        '<svg width="165" height="36" viewBox="0 0 180 38" fill="none" style="opacity:0.9;">'
        '<polyline points="0,22 44,22 56,22 66,6 76,34 86,14 96,22 130,22 140,12 148,30 156,19 164,22 180,22" '
        'stroke="#22d3ee" stroke-width="1.8" fill="none" style="filter:drop-shadow(0 0 6px #22d3ee);"/></svg>'
    )
    st.markdown(
        f"""
        <div class="top-header-bar">
            <div style="display:flex;align-items:center;gap:13px;">
                {shield_svg}
                <div>
                    <div style="font-size:1.34rem;font-weight:800;color:#f8fafc;letter-spacing:-0.01em;line-height:1.15;">
                        Hospital Code Blue &amp; <span style="color:#22d3ee;">ER</span> Bed-Gridlock Prediction System
                    </div>
                    <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px;letter-spacing:0.03em;">
                        Real-Time Monitoring &nbsp;•&nbsp; Predictive Analytics &nbsp;•&nbsp; Intelligent Response
                    </div>
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:18px;">
                {ecg_svg}
                <div style="text-align:right;">
                    <div style="display:flex;align-items:center;justify-content:flex-end;gap:7px;font-size:0.84rem;font-weight:700;color:#4ade80;">
                        <span style="width:9px;height:9px;border-radius:50%;background:#22c55e;box-shadow:0 0 8px #22c55e;display:inline-block;"></span>
                        System Online
                    </div>
                    <div style="font-size:0.74rem;color:#94a3b8;margin-top:2px;">{now_str} &nbsp;•&nbsp; {status_label}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_neon_kpi_row(metrics: dict, kpis: dict) -> None:
    occ = metrics["er_occupancy_pct"]
    occ_delta = occ - kpis["avg_occupancy_pct"]
    prob_pct = metrics["gridlock_prob"] * 100.0
    ed_dur = metrics["avg_wait_time_min"]
    ed_delta = ed_dur - kpis["avg_wait_min"]
    los = metrics["predicted_los"]
    los_delta = los - kpis["avg_los_hours"]

    if prob_pct >= 70.0:
        risk_word, risk_col, risk_grad = "CRITICAL", "#f87171", "linear-gradient(90deg, #f97316, #ef4444)"
    elif prob_pct >= 40.0:
        risk_word, risk_col, risk_grad = "HIGH", "#fb923c", "linear-gradient(90deg, #f59e0b, #f97316)"
    else:
        risk_word, risk_col, risk_grad = "LOW", "#4ade80", "linear-gradient(90deg, #22c55e, #14b8a6)"

    bed_icon = (
        '<svg width="36" height="32" viewBox="0 0 36 28" fill="none" style="flex-shrink:0;filter:drop-shadow(0 0 6px rgba(34,211,238,0.5));">'
        '<path d="M3 22V6C3 5.2 3.7 4.5 4.5 4.5H6.5C7.3 4.5 8 5.2 8 6V14H31C32.7 14 34 15.3 34 17V22H31V19.5H6V22H3Z" fill="#22d3ee"/>'
        '<rect x="10" y="8" width="7" height="4" rx="1.6" fill="#67e8f9"/><rect x="19" y="9" width="13.5" height="3" rx="1.2" fill="#38bdf8" opacity="0.8"/></svg>'
    )
    warn_icon = (
        f'<svg width="34" height="32" viewBox="0 0 36 32" fill="none" style="flex-shrink:0;filter:drop-shadow(0 0 7px {risk_col}88);">'
        f'<path d="M18 3L34 29H2L18 3Z" fill="{risk_col}24" stroke="{risk_col}" stroke-width="2.4" stroke-linejoin="round"/>'
        f'<path d="M18 12V19M18 23.5H18.02" stroke="{risk_col}" stroke-width="2.8" stroke-linecap="round"/></svg>'
    )
    clock_icon = (
        '<svg width="34" height="34" viewBox="0 0 36 36" fill="none" style="flex-shrink:0;filter:drop-shadow(0 0 6px rgba(56,189,248,0.5));">'
        '<circle cx="18" cy="18" r="14" fill="rgba(56,189,248,0.14)" stroke="#38bdf8" stroke-width="2.4"/>'
        '<path d="M18 10V18L24 21.5" stroke="#7dd3fc" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    cal_icon = (
        '<svg width="34" height="34" viewBox="0 0 36 36" fill="none" style="flex-shrink:0;filter:drop-shadow(0 0 6px rgba(168,85,247,0.55));">'
        '<rect x="4" y="7" width="28" height="24" rx="4" fill="rgba(168,85,247,0.16)" stroke="#a855f7" stroke-width="2.2"/>'
        '<path d="M4 14H32M12 4V9M24 4V9" stroke="#c084fc" stroke-width="2.2" stroke-linecap="round"/>'
        '<rect x="10" y="18" width="4" height="3.5" rx="0.8" fill="#c084fc"/><rect x="16" y="18" width="4" height="3.5" rx="0.8" fill="#c084fc"/>'
        '<rect x="22" y="18" width="4" height="3.5" rx="0.8" fill="#c084fc"/><rect x="10" y="23.5" width="4" height="3.5" rx="0.8" fill="#a855f7"/></svg>'
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        d_col = "#f87171" if occ_delta > 4 else "#4ade80"
        st.markdown(
            f'<div class="neon-kpi"><div class="neon-kpi-top">{bed_icon}<div>'
            f'<div class="neon-kpi-label">ER Occupancy ({metrics["total_beds"]}-Bed View)</div>'
            f'<div class="neon-kpi-val-row"><span class="neon-kpi-val">{occ:.0f}%</span>'
            f'<span class="neon-kpi-delta" style="color:{d_col};">{"▲" if occ_delta >= 0 else "▼"} {abs(occ_delta):.0f}%</span>'
            f"</div></div></div>"
            f'<div class="neon-bar-track"><div class="neon-bar-fill" style="width:{min(100, occ):.0f}%;'
            f'background:linear-gradient(90deg, #06b6d4, #22c55e);box-shadow:0 0 10px #22d3ee;"></div></div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="neon-kpi"><div class="neon-kpi-top">{warn_icon}<div>'
            f'<div class="neon-kpi-label">Gridlock Risk (4-Hr ML)</div>'
            f'<div class="neon-kpi-val-row"><span class="neon-kpi-val" style="color:{risk_col};">{risk_word}</span>'
            f'<span class="neon-kpi-delta" style="color:{risk_col};">{prob_pct:.0f}% prob</span></div></div></div>'
            f'<div class="neon-bar-track"><div class="neon-bar-fill" style="width:{min(100, max(8, prob_pct)):.0f}%;'
            f'background:{risk_grad};box-shadow:0 0 10px {risk_col};"></div></div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        w_col = "#f87171" if ed_delta > 15 else "#4ade80"
        w_pct = min(100, max(12, (ed_dur / 600.0) * 100.0))
        st.markdown(
            f'<div class="neon-kpi"><div class="neon-kpi-top">{clock_icon}<div>'
            f'<div class="neon-kpi-label">Avg ER Duration</div>'
            f'<div class="neon-kpi-val-row"><span class="neon-kpi-val">{ed_dur:.0f} min</span>'
            f'<span class="neon-kpi-delta" style="color:{w_col};">{"▲" if ed_delta >= 0 else "▼"} {abs(ed_delta):.0f}m</span>'
            f"</div></div></div>"
            f'<div class="neon-bar-track"><div class="neon-bar-fill" style="width:{w_pct:.0f}%;'
            f'background:linear-gradient(90deg, #0ea5e9, #38bdf8);box-shadow:0 0 10px #38bdf8;"></div></div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        l_col = "#f59e0b" if los_delta > 10 else "#4ade80"
        l_pct = min(100, max(15, (los / 300.0) * 100.0))
        st.markdown(
            f'<div class="neon-kpi"><div class="neon-kpi-top">{cal_icon}<div>'
            f'<div class="neon-kpi-label">Predicted LOS</div>'
            f'<div class="neon-kpi-val-row"><span class="neon-kpi-val">{los:.1f} hrs</span>'
            f'<span class="neon-kpi-delta" style="color:{l_col};">{"▲" if los_delta >= 0 else "▼"} {abs(los_delta):.1f}h</span>'
            f"</div></div></div>"
            f'<div class="neon-bar-track"><div class="neon-bar-fill" style="width:{l_pct:.0f}%;'
            f'background:linear-gradient(90deg, #8b5cf6, #c084fc);box-shadow:0 0 10px #a855f7;"></div></div></div>',
            unsafe_allow_html=True,
        )


def _render_step_dots_html(current_stage: int) -> str:
    dots = []
    for s in range(1, 7):
        dot = (
            '<span style="width:10px;height:10px;border-radius:50%;background:#22d3ee;box-shadow:0 0 8px #22d3ee;display:inline-block;"></span>'
            if s <= current_stage
            else '<span style="width:10px;height:10px;border-radius:50%;border:1.5px solid #475569;display:inline-block;"></span>'
        )
        conn = f'<span style="width:14px;height:2px;background:{"#22d3ee" if s < current_stage else "#334155"};display:inline-block;"></span>' if s < 6 else ""
        dots.append(dot + conn)
    return f'<div style="display:flex;align-items:center;gap:2px;"><span style="font-size:0.8rem;font-weight:700;color:#cbd5e1;margin-right:8px;">Step {current_stage} / 6</span>{"".join(dots)}</div>'


def _render_simulation_scenario_card(snap: dict, show_controls: bool = True) -> None:
    meta = snap["meta"]
    stage_num = meta.stage
    m = snap["metrics"]
    cluster_dot = "#ef4444" if "Trauma" in m["cluster_label"] else ("#10b981" if "Recovery" in m["cluster_label"] else ("#f59e0b" if "Wave" in m["cluster_label"] else "#22c55e"))
    alert_bg = (
        "rgba(185, 28, 28, 0.28)"
        if stage_num in (3, 5)
        else ("rgba(217, 119, 6, 0.24)" if stage_num == 4 else ("rgba(16, 185, 129, 0.22)" if stage_num == 6 else "rgba(14, 165, 233, 0.18)"))
    )
    alert_icon = "🚨" if stage_num == 5 else ("⚠️" if stage_num in (3, 4) else ("✅" if stage_num == 6 else "🟢"))

    ward_svg = render_isometric_er_ward_svg(snap["bed_slots"], stage=stage_num, occupancy_pct=m["er_occupancy_pct"])
    ring_html = render_circular_risk_ring_html(m["gridlock_prob"] * 100.0)

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:0.65rem;">
                <div style="font-size:1.02rem;font-weight:800;color:#f8fafc;">🚀 Simulation Scenario
                    <span style="font-size:0.74rem;font-weight:500;color:#94a3b8;margin-left:6px;">({snap["timestamp_label"]})</span>
                </div>
                {_render_step_dots_html(stage_num)}
            </div>
            <div class="surge-callout" style="background:{alert_bg};border:1px solid {meta.accent}88;">
                <span style="font-size:1.25rem;line-height:1;">{alert_icon}</span>
                <div>
                    <div style="font-size:0.9rem;font-weight:800;color:#f8fafc;">{meta.title}</div>
                    <div style="font-size:0.78rem;color:#e2e8f0;">{meta.narrative}</div>
                </div>
            </div>
            <div style="display:grid;grid-template-columns:1.36fr 0.94fr;gap:14px;align-items:center;margin-bottom:0.65rem;">
                <div>{ward_svg}</div>
                <div style="padding:0.1rem 0.2rem;">
                    <div style="font-size:0.86rem;font-weight:700;color:#e2e8f0;margin-bottom:0.55rem;">Current Scenario</div>
                    <div style="display:flex;flex-direction:column;gap:8px;font-size:0.82rem;">
                        <div style="display:flex;align-items:center;gap:9px;">
                            <span style="color:#38bdf8;font-size:1rem;">👥</span>
                            <div><div style="font-size:0.72rem;color:#94a3b8;">Active Patients (Real)</div>
                            <div style="font-size:1.06rem;font-weight:800;color:#f8fafc;">{m["active_patients"]}</div></div>
                        </div>
                        <div style="display:flex;align-items:center;gap:9px;">
                            <span style="color:#38bdf8;font-size:1rem;">🛏️</span>
                            <div><div style="font-size:0.72rem;color:#94a3b8;">Occupied ER Bays</div>
                            <div style="font-size:1.06rem;font-weight:800;color:#f8fafc;">{m["active_patients"]} / {m["total_beds"]}</div></div>
                        </div>
                        <div style="display:flex;align-items:center;gap:9px;">
                            <span style="color:#38bdf8;font-size:1rem;">🧩</span>
                            <div><div style="font-size:0.72rem;color:#94a3b8;">Arrival Cluster (K-Means)</div>
                            <div style="font-size:0.88rem;font-weight:700;color:#f8fafc;">
                                <span style="color:{cluster_dot};">●</span> {m["cluster_label"]}
                            </div></div>
                        </div>
                    </div>
                    {ring_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if show_controls:
            b1, b2, b3 = st.columns([1.0, 1.55, 0.9])
            with b1:
                st.button(
                    "← Previous",
                    key=f"prev_btn_{st.session_state['nav_page']}",
                    on_click=_set_stage,
                    args=(stage_num - 1,),
                    disabled=(stage_num <= 1),
                    width="stretch",
                )
            with b2:
                st.button(
                    "Next Step →" if stage_num < 6 else "Restart Simulation ↺",
                    key=f"next_btn_{st.session_state['nav_page']}",
                    on_click=_set_stage,
                    args=(stage_num + 1 if stage_num < 6 else 1,),
                    type="primary",
                    width="stretch",
                )
            with b3:
                st.button(
                    "↺ Reset",
                    key=f"reset_btn_{st.session_state['nav_page']}",
                    on_click=_set_stage,
                    args=(1,),
                    width="stretch",
                )


# ==================== INIT & LOAD ====================
_init_session_state()
_inject_cockpit_css()
los_model, gridlock_model, model_status = _load_models()


# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;padding:0.4rem 0 0.85rem 0;border-bottom:1px solid rgba(56,189,248,0.16);margin-bottom:0.75rem;">
            <svg width="78" height="48" viewBox="0 0 90 52" fill="none" style="display:block;margin:0 auto 4px auto;">
                <rect x="37" y="6" width="16" height="36" rx="3.5" fill="url(#crossG)" style="filter:drop-shadow(0 0 10px rgba(34,211,238,0.65));"/>
                <rect x="27" y="16" width="36" height="16" rx="3.5" fill="url(#crossG)" style="filter:drop-shadow(0 0 10px rgba(34,211,238,0.65));"/>
                <polyline points="2,28 24,28 32,28 38,14 44,39 50,21 56,28 88,28" stroke="#ecfeff" stroke-width="2" fill="none"/>
                <defs><linearGradient id="crossG" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#14b8a6"/></linearGradient></defs>
            </svg>
            <div style="font-size:1.12rem;font-weight:800;letter-spacing:0.06em;color:#f8fafc;">
                ER <span style="color:#22d3ee;">INTELLIGENCE</span>
            </div>
            <div style="font-size:0.7rem;color:#64748b;letter-spacing:0.08em;text-transform:uppercase;">
                Command &amp; Prediction
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio("Navigation", options=NAV_KEYS, format_func=lambda k: NAV_LABELS[k], key="nav_page", label_visibility="collapsed")

    with st.expander("⚙️ Capacity & Data Settings", expanded=False):
        cap_preset = st.radio(
            "Bed Capacity Lens",
            options=["ER Wing Stress-Test (45 Beds)", "Member 1 Hospital-Wide (135 Beds)"],
            index=0 if int(st.session_state["total_beds"]) <= 60 else 1,
        )
        st.session_state["total_beds"] = ER_WING_STRESS_BEDS_DEFAULT if "45" in cap_preset else HOSPITAL_WIDE_BEDS_M1
        if st.button("🔄 Reload Member 1 & 2 Files", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    st.markdown(render_sidebar_hospital_svg(), unsafe_allow_html=True)

df, patients_df = _load_data(int(st.session_state["total_beds"]))
kpis = compute_bottleneck_kpis(df, patients_df)

snap = get_stage_snapshot(
    df=df,
    patients_df=patients_df,
    los_model=los_model,
    gridlock_model=gridlock_model,
    stage=st.session_state["sim_stage"],
    total_beds=int(st.session_state["total_beds"]),
    extra_beds=int(st.session_state["stage6_extra_beds"]),
    wait_reduction_pct=int(st.session_state["stage6_wait_reduction"]),
)

_render_top_header(model_status)


# ==================== PAGE 1: UNIFIED BENTO DASHBOARD ====================
if page == "Dashboard":
    _render_neon_kpi_row(snap["metrics"], kpis)
    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    mid_l, mid_r = st.columns([1.36, 1.0], gap="medium")
    with mid_l:
        _render_simulation_scenario_card(snap, show_controls=True)

    with mid_r:
        with st.container(border=True):
            st.markdown('<div style="font-size:0.95rem;font-weight:700;color:#f8fafc;margin-bottom:0.1rem;">📊 ER Occupancy Trend</div>', unsafe_allow_html=True)
            st.plotly_chart(plot_er_occupancy_trend_cockpit(snap["history_df"], snap["future_df"], height=210), width="stretch")

        st.markdown(render_svg_bed_grid_html(snap["bed_slots"], title="Bed Availability", compact=True), unsafe_allow_html=True)

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    bot_l, bot_m, bot_r = st.columns([1.22, 0.94, 1.06], gap="medium")
    with bot_l:
        st.markdown(
            render_patient_table_html(snap["patient_cards"], max_rows=4, title="Patient Activity", is_real_patients=snap["is_real_patients"]),
            unsafe_allow_html=True,
        )
    with bot_m:
        st.markdown(render_key_insights_html(snap["input_features"], snap["metrics"], kpis), unsafe_allow_html=True)
    with bot_r:
        with st.container(border=True):
            extra_b = int(st.session_state["stage6_extra_beds"])
            cur_risk_pct = (
                snap["before_metrics"]["gridlock_prob"] * 100.0
                if snap["meta"].stage == 6
                else snap["metrics"]["gridlock_prob"] * 100.0
            )
            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
                    <span style="font-size:0.95rem;font-weight:700;color:#f8fafc;">🎛️ What-If Intervention</span>
                    <span style="background:linear-gradient(90deg,#06b6d4,#14b8a6);color:#03131d;
                          font-size:0.74rem;font-weight:800;padding:3px 10px;border-radius:7px;">+{extra_b} Beds</span>
                </div>
                <div style="font-size:0.76rem;color:#94a3b8;margin-bottom:0.05rem;">Increase ER Capacity By:</div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state["stage6_extra_beds"] = st.slider(
                "Increase ER Capacity By", 5, 25, extra_b, step=1, label_visibility="collapsed", key="cockpit_extra_beds_slider"
            )
            live_after = get_stage_snapshot(
                df=df,
                patients_df=patients_df,
                los_model=los_model,
                gridlock_model=gridlock_model,
                stage=6,
                total_beds=int(st.session_state["total_beds"]),
                extra_beds=int(st.session_state["stage6_extra_beds"]),
                wait_reduction_pct=int(st.session_state["stage6_wait_reduction"]),
            )
            after_risk_pct = live_after["metrics"]["gridlock_prob"] * 100.0

            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:8px;margin:0.25rem 0 0.55rem 0;">
                    <div style="flex:1;background:rgba(185,28,28,0.22);border:1px solid rgba(248,113,113,0.45);
                         border-radius:10px;padding:0.42rem;text-align:center;">
                        <div style="font-size:0.7rem;color:#fca5a5;">Current Risk</div>
                        <div style="font-size:1.22rem;font-weight:800;color:#f87171;">{cur_risk_pct:.0f}%</div>
                    </div>
                    <div style="color:#38bdf8;font-size:1.2rem;font-weight:800;">→</div>
                    <div style="flex:1;background:rgba(16,185,129,0.20);border:1px solid rgba(52,211,153,0.45);
                         border-radius:10px;padding:0.42rem;text-align:center;">
                        <div style="font-size:0.7rem;color:#6ee7b7;">After Intervention</div>
                        <div style="font-size:1.22rem;font-weight:800;color:#34d399;">{after_risk_pct:.0f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button("✓ Apply Changes", on_click=_apply_intervention, type="primary", width="stretch")


# ==================== PAGE 2: 6-STAGE SIMULATION ====================
elif page == "Simulation":
    _render_neon_kpi_row(snap["metrics"], kpis)
    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    stage_num = snap["meta"].stage
    j_cols = st.columns(6)
    for s_idx, col in enumerate(j_cols, start=1):
        with col:
            st.button(
                f"0{s_idx} · {STAGE_DEFS[s_idx].badge}",
                key=f"sim_jump_{s_idx}",
                on_click=_set_stage,
                args=(s_idx,),
                type=("primary" if s_idx == stage_num else "secondary"),
                width="stretch",
            )

    st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
    _render_simulation_scenario_card(snap, show_controls=True)
    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)

    if stage_num == 1:
        c1, c2 = st.columns([1.25, 1.0])
        with c1:
            st.markdown(render_bed_grid_html(snap["bed_slots"], title="Stage 1 — Green Baseline Bed Grid"), unsafe_allow_html=True)
        with c2:
            st.markdown(render_patient_cards_html(snap["patient_cards"], header_title="Stage 1 — Active Patient Records", is_real_patients=snap["is_real_patients"]), unsafe_allow_html=True)
    elif stage_num == 2:
        c1, c2 = st.columns([1.25, 1.0])
        with c1:
            st.plotly_chart(plot_arrival_trend(snap["history_df"], highlight_trauma=False, title="Stage 2 — Incoming Arrivals & Active Census"), width="stretch")
        with c2:
            st.markdown(render_patient_cards_html(snap["patient_cards"], header_title="Stage 2 — Rising Queue & Admissions", is_real_patients=snap["is_real_patients"]), unsafe_allow_html=True)
    elif stage_num == 3:
        c1, c2 = st.columns([1.25, 1.0])
        with c1:
            st.plotly_chart(plot_arrival_trend(snap["history_df"], highlight_trauma=True, title="Stage 3 — Cluster 1 Trauma Surge Highlighted in Orange"), width="stretch")
        with c2:
            st.markdown(render_patient_cards_html(snap["patient_cards"], header_title="Stage 3 — High-Acuity Emergency Cases", is_real_patients=snap["is_real_patients"]), unsafe_allow_html=True)
    elif stage_num == 4:
        c1, c2 = st.columns([0.95, 1.45])
        with c1:
            st.plotly_chart(plot_gridlock_gauge(snap["metrics"]["gridlock_prob"]), width="stretch")
            st.info(
                f"**Occupancy vs. Gridlock Risk**: Current ER occupancy is **{snap['metrics']['er_occupancy_pct']:.1f}%**, "
                f"while the classifier estimates a **{snap['metrics']['gridlock_prob'] * 100:.1f}% probability** of >90% breach within 4 hours."
            )
        with c2:
            st.plotly_chart(plot_four_hour_forecast(snap["history_df"], snap["future_df"], snap["metrics"]["gridlock_prob"]), width="stretch")
    elif stage_num == 5:
        c1, c2 = st.columns([1.25, 1.0])
        with c1:
            st.markdown(render_bed_grid_html(snap["bed_slots"], title="Stage 5 — Critical Saturated ER Bed Grid"), unsafe_allow_html=True)
        with c2:
            st.markdown(render_patient_cards_html(snap["patient_cards"], header_title="Stage 5 — Peak Census & Boarding Queue", is_real_patients=snap["is_real_patients"]), unsafe_allow_html=True)
    else:
        ic1, ic2 = st.columns(2)
        with ic1:
            st.session_state["stage6_extra_beds"] = st.slider("Add Overflow ER Beds (+beds)", 5, 25, int(st.session_state["stage6_extra_beds"]), step=1)
        with ic2:
            st.session_state["stage6_wait_reduction"] = st.slider("Expedited Discharge Duration Reduction (%)", 0, 40, int(st.session_state["stage6_wait_reduction"]), step=5)
        snap = get_stage_snapshot(
            df=df,
            patients_df=patients_df,
            los_model=los_model,
            gridlock_model=gridlock_model,
            stage=6,
            total_beds=int(st.session_state["total_beds"]),
            extra_beds=int(st.session_state["stage6_extra_beds"]),
            wait_reduction_pct=int(st.session_state["stage6_wait_reduction"]),
        )
        c1, c2 = st.columns([1.15, 1.15])
        with c1:
            st.plotly_chart(plot_intervention_comparison(snap["before_metrics"], snap["metrics"]), width="stretch")
        with c2:
            st.markdown(render_bed_grid_html(snap["bed_slots"], title=f"Stage 6 — Post-Intervention Grid (+{snap['extra_beds']} Overflow)"), unsafe_allow_html=True)

    reasons_html = "".join(f"<li style='margin-bottom:4px;'>{r}</li>" for r in snap["reasons"])
    st.markdown(
        f'<div class="cockpit-panel" style="padding:0.9rem 1.1rem;margin-top:0.8rem;">'
        f'<div style="font-size:0.78rem;text-transform:uppercase;letter-spacing:0.08em;color:#22d3ee;font-weight:700;margin-bottom:0.4rem;">'
        f"🧠 MODEL EXPLANATION — STAGE 0{stage_num} DRIVERS</div>"
        f'<ul style="margin:0;padding-left:1.2rem;font-size:0.85rem;color:#e2e8f0;">{reasons_html}</ul></div>',
        unsafe_allow_html=True,
    )


# ==================== PAGE 3: ANALYTICS ====================
elif page == "Analytics":
    st.markdown("### 📊 Predictive Analytics — Member 1 Real Processed Dataset")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Peak Active Census", f"{kpis['peak_active_patients']} pts", f"{kpis['peak_occupancy_135_pct']}% of 135 beds")
    a2.metric("ER Stress-Test >90% Hours", f"{kpis['over_90_hours']} hrs", f"Peak {kpis['peak_occupancy_pct']}% @ {st.session_state['total_beds']} beds")
    a3.metric("Cleaned Patient Records", f"{kpis['total_patients']}", f"Median LOS: {kpis['avg_los_hours']} hrs")
    a4.metric("Avg ER Duration", f"{kpis['avg_wait_min']:.0f} min", "Registration-to-exit")

    r1_l, r1_r = st.columns(2)
    with r1_l:
        peak_idx = int(df["active_patients"].idxmax())
        win_df = df.iloc[max(0, peak_idx - 36) : min(len(df), peak_idx + 12)]
        st.plotly_chart(plot_arrival_trend(win_df, highlight_trauma=True, title="Peak-Census Arrival & Surge Window"), width="stretch")
    with r1_r:
        st.plotly_chart(plot_four_hour_forecast(snap["history_df"], snap["future_df"], snap["metrics"]["gridlock_prob"]), width="stretch")

    st.plotly_chart(plot_occupancy_timeline(df, last_n_hours=360), width="stretch")

    st.markdown("#### Member 1 K-Means Arrival Cluster Summary (`hourly_processed.csv`)")
    st.dataframe(cluster_summary_table(df), width="stretch", hide_index=True)


# ==================== PAGE 4: PATIENT ACTIVITY ====================
elif page == "Patient Activity":
    st.markdown("### 👥 Real Patient Activity Monitor (`data/processed/patient_cleaned.csv`)")
    sel_s = st.select_slider(
        "Inspect Active Patients Across Simulation Stages",
        options=[1, 2, 3, 4, 5, 6],
        value=int(st.session_state["sim_stage"]),
        format_func=lambda s: f"Stage 0{s}: {STAGE_DEFS[s].badge}",
    )
    if sel_s != st.session_state["sim_stage"]:
        _set_stage(sel_s)
        st.rerun()

    st.markdown(render_patient_flow_pipeline_html(snap["metrics"], snap["input_features"]), unsafe_allow_html=True)
    st.markdown(
        render_patient_cards_html(snap["patient_cards"], header_title=f"Stage 0{snap['meta'].stage} — Real Active Patients ({snap['timestamp_label']})", columns=4, is_real_patients=True),
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    st.markdown(render_bed_grid_html(snap["bed_slots"], title="Synchronized Live ER Bed Availability"), unsafe_allow_html=True)

    with st.expander("Browse Full Member 1 Cleaned Patient Table (129 Records)"):
        show_cols = [c for c in ["subject_id", "hadm_id", "admission_type", "diagnosis", "los_hours", "ed_duration_min", "aligned_admittime", "aligned_dischtime"] if c in patients_df.columns]
        st.dataframe(patients_df[show_cols], width="stretch", hide_index=True)


# ==================== PAGE 5: BOTTLENECK ANALYSIS (MODULE 4) ====================
elif page == "Bottleneck Analysis":
    st.markdown("### ⚠️ Module 4: ER Bottleneck Analysis")
    b1, b2 = st.columns(2)
    with b1:
        st.plotly_chart(plot_peak_hour_heatmap(df), width="stretch")
    with b2:
        st.plotly_chart(
            plot_feature_importance(gridlock_model, df, target_col="gridlock_next_4h_stress", title_prefix="2. Bottleneck Drivers — 4-Hr Gridlock"),
            width="stretch",
        )

    b3, b4 = st.columns(2)
    with b3:
        st.plotly_chart(plot_cluster_wait_time(df), width="stretch")
    with b4:
        st.plotly_chart(plot_cluster_gridlock_rates(df), width="stretch")

    b5, b6 = st.columns(2)
    with b5:
        st.plotly_chart(plot_bottleneck_scatter(df), width="stretch")
    with b6:
        st.plotly_chart(plot_top_diagnoses(patients_df), width="stretch")


# ==================== PAGE 6: WHAT-IF SCENARIO LAB ====================
elif page == "What-If Scenario":
    st.markdown("### 🎛️ Custom What-If Scenario & Live ML Predictor")
    st.caption(
        "Adjust any slider below or click a quick preset to test live 4-Hour Gridlock Probability and Patient LOS predictions."
    )

    def _apply_whatif_preset(h: int, d: int, adm: int, pts: int, em: float, ed: float, cl: int) -> None:
        st.session_state["manual_hour"] = h
        st.session_state["manual_day"] = d
        st.session_state["manual_admissions"] = adm
        st.session_state["manual_active_pts"] = pts
        st.session_state["manual_emerg"] = em
        st.session_state["manual_ed_dur"] = ed
        st.session_state["manual_cluster"] = cl

    wp1, wp2, wp3 = st.columns(3)
    with wp1:
        st.button(
            "🟢 Quiet Baseline (20 pts, 44%)",
            on_click=_apply_whatif_preset,
            args=(10, 1, 1, 20, 25.0, 210.0, 2),
            width="stretch",
        )
    with wp2:
        st.button(
            "🟡 Pre-Breach Surge (40 pts, 89%)",
            on_click=_apply_whatif_preset,
            args=(14, 1, 2, 40, 100.0, 350.0, 0),
            width="stretch",
        )
    with wp3:
        st.button(
            "🔴 Code Blue Peak (44 pts, 98%)",
            on_click=_apply_whatif_preset,
            args=(16, 1, 3, 44, 100.0, 420.0, 1),
            type="primary",
            width="stretch",
        )

    st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
    in_c, out_c = st.columns([1.05, 1.45])
    with in_c:
        m_hour = st.slider("Hour of Day (0–23)", 0, 23, key="manual_hour")
        m_day = st.selectbox("Day of Week", options=list(range(7)), format_func=lambda d: DAY_NAMES[d], key="manual_day")
        m_adm = st.slider("Hourly Admissions Count", 0, 10, key="manual_admissions")
        m_pts = st.slider("Active Admitted Patients", 1, max(60, int(st.session_state["total_beds"])), key="manual_active_pts")
        m_em = st.slider("Emergency Share (%)", 0.0, 100.0, step=5.0, key="manual_emerg")
        m_ed = st.slider("Avg ER Duration (min)", 60.0, 720.0, step=10.0, key="manual_ed_dur")
        m_cluster = st.selectbox(
            "Member 1 K-Means Arrival Cluster",
            options=[-1, 0, 1, 2],
            format_func=lambda c: f"Cluster {c}: {CLUSTER_LABELS[c]}",
            key="manual_cluster",
        )

    m_occ = round(min(100.0, (m_pts / max(int(st.session_state["total_beds"]), 1)) * 100.0), 1)
    custom_in = {
        "hour_of_day": m_hour,
        "hour": m_hour,
        "day_of_week": m_day,
        "admissions_count": float(m_adm),
        "avg_ed_duration_min": m_ed,
        "avg_wait_time_min": m_ed,
        "emergency_pct": m_em,
        "occupancy_pct": m_occ,
        "er_occupancy_pct": m_occ,
        "active_patients": m_pts,
        "arrival_cluster": m_cluster,
        "cluster_id": m_cluster,
        "available_beds": max(0, int(st.session_state["total_beds"]) - m_pts),
    }
    c_cls, c_prob = predict_gridlock_probability(gridlock_model, custom_in)
    c_los = predict_los_hours(los_model, custom_in)

    with out_c:
        m1, m2, m3 = st.columns(3)
        m1.metric("Simulated ER Occupancy", f"{m_occ:.1f}%", f"{m_pts} / {st.session_state['total_beds']} beds")
        m2.metric("4-Hr ML Gridlock Risk", f"{c_prob * 100:.1f}%", "ALERT (1)" if c_cls == 1 else "Normal (0)")
        m3.metric("Predicted Patient LOS", f"{c_los:.1f} hrs", "LOS Regressor")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(plot_gridlock_gauge(c_prob), width="stretch")
        with g2:
            st.plotly_chart(plot_live_risk_comparison(custom_in, df), width="stretch")


# ==================== PAGE 7: ABOUT & TEAM INTEGRATION ====================
elif page == "About":
    st.markdown("### ℹ️ Simulation Assumptions, Team Integration & Model Status")
    st.info(
        """
        **Documented Assumptions (Aligned with Member 1's `docs/data_dictionary.md`)**:
        1. **Real Processed Dataset**: Contains **129 cleaned patient records** (`data/processed/patient_cleaned.csv`) aligned into a common 30-day window (`3,097` hourly intervals in `data/processed/hourly_processed.csv`).
        2. **Hospital-Wide vs. ER-Wing Capacity Lens**: Member 1 assumed **135 inpatient beds** (yielding max `33.33%` occupancy for 45 peak active patients and `0` gridlock-positive rows). To demonstrate >90% Code Blue alerts and What-If overflow interventions on the real census curve, this dashboard defaults to a **45-bed ER-wing stress-test lens** (switchable back to 135 beds anytime in the sidebar).
        3. **ER Duration vs. Wait Time**: `avg_ed_duration_min` represents ER registration-to-exit duration, not verified triage wait time.
        4. **Separate Occupancy vs. 4-Hour Gridlock Probability**: Current occupancy reflects present bed utilization; the classifier outputs the separate probability of exceeding 90% within the next 4 hours.
        """
    )

    s1, s2, s3 = st.columns(3)
    s1.metric("Member 1 — Real Processed CSVs", "Connected" if model_status["member1_data_loaded"] else "Missing")
    s2.metric("Member 2 — models/los_model.pkl", "Active" if model_status["member2_los_loaded"] else "Waiting (Fallback Active)")
    s3.metric("Member 2 — models/gridlock_model.pkl", "Active" if model_status["member2_gridlock_loaded"] else "Waiting (Fallback Active)")

    metrics_json = model_status.get("metrics", {})
    if metrics_json:
        st.markdown("#### Member 2 Model Evaluation Summary (`reports/model_metrics.json`)")
        grid_m = metrics_json.get("gridlock_model", {})
        los_m = metrics_json.get("los_model", {})

        st.markdown(f"**Module 3 — 4-Hour Gridlock Classification (`{grid_m.get('model', grid_m.get('algorithm', 'Classifier'))}`)**")
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Accuracy", f"{float(grid_m.get('accuracy', 0)) * 100:.1f}%" if "accuracy" in grid_m else "—")
        g2.metric("Precision", f"{float(grid_m.get('precision', 0)) * 100:.1f}%")
        g3.metric("Recall", f"{float(grid_m.get('recall', 0)) * 100:.1f}%")
        g4.metric("F1 Score", f"{float(grid_m.get('f1_score', grid_m.get('f1', 0))):.3f}")
        g5.metric("ROC-AUC", f"{float(grid_m.get('roc_auc', 0)):.3f}")
        if grid_m.get("validation_warning"):
            st.warning(f"**Validation Note (Member 2):** {grid_m['validation_warning']}")

        st.markdown(f"**Module 2 — Patient Length of Stay Regression (`{los_m.get('model', los_m.get('algorithm', 'Regressor'))}`)**")
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("MAE", f"{float(los_m.get('mae_hours', 0)):.1f} hrs" if "mae_hours" in los_m else "—")
        l2.metric("RMSE", f"{float(los_m.get('rmse_hours', 0)):.1f} hrs")
        l3.metric("R² Score", f"{float(los_m.get('r2_score', los_m.get('r2', 0))):.3f}")
        l4.metric("Split", str(los_m.get("evaluation_method", "80/20")))
        if los_m.get("performance_note"):
            st.info(f"**Performance Note (Member 2):** {los_m['performance_note']}")

        with st.expander("View Raw `reports/model_metrics.json`"):
            st.json(metrics_json)

    st.code(
        "Read-only paths consumed from ER-Intelligence repo root:\n"
        "  Member 1 -> ../data/processed/hourly_processed.csv\n"
        "  Member 1 -> ../data/processed/patient_cleaned.csv\n"
        "  Member 1 -> ../models/kmeans_model.pkl\n"
        "  Member 2 -> ../models/los_model.pkl         (auto-loaded when pushed)\n"
        "  Member 2 -> ../models/gridlock_model.pkl    (auto-loaded when pushed)\n"
        "  Member 2 -> ../reports/model_metrics.json   (auto-loaded when pushed)\n\n"
        f"Fallback feature order:\n  {FEATURE_COLS}\n"
        "  (Auto-aligns to model.feature_names_in_ for any Member 2 scikit-learn model/pipeline.)",
        language="text",
    )


# ==================== PERSISTENT DISCLAIMER ====================
st.markdown(f'<div class="disclaimer-footer">⚠️ {SIMULATION_DISCLAIMER}</div>', unsafe_allow_html=True)
