"""High-tech visual components for the Hospital Code Blue & ER Bed-Gridlock Cockpit.

Includes:
- Live data-driven 3D Isometric ER Ward SVG
- Miniature glowing SVG Hospital Bed Grid (Available / Occupied / Critical / Overflow)
- Glowing SVG Circular 4-Hour Gridlock Risk Donut Ring
- Cockpit ER Occupancy Trend (Cyan Actual + Purple Dashed Prediction + Red Peak Pill)
- Real Patient Activity Table & Cards (populated from Member 1's patient_cleaned.csv)
- Key Insights 3-bullet icon card & Sidebar Night Hospital SVG
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.bottleneck_eda import _apply_theme
from src.schema import GRIDLOCK_THRESHOLD_PCT

BED_STATUS_STYLES: dict[str, dict[str, str]] = {
    "Available": {"color": "#22c55e", "glow": "rgba(34, 197, 94, 0.55)", "text": "#86efac"},
    "Overflow Open": {"color": "#14b8a6", "glow": "rgba(20, 184, 166, 0.6)", "text": "#5eead4"},
    "Occupied": {"color": "#f59e0b", "glow": "rgba(245, 158, 11, 0.50)", "text": "#fde68a"},
    "High-Acuity": {"color": "#f97316", "glow": "rgba(249, 115, 22, 0.55)", "text": "#fed7aa"},
    "Critical": {"color": "#ef4444", "glow": "rgba(239, 68, 68, 0.65)", "text": "#fecaca"},
}

ACUITY_BADGES: dict[str, tuple[str, str]] = {
    "Critical": ("#dc2626", "#fff1f2"),
    "High": ("#ea580c", "#fff7ed"),
    "Moderate": ("#d97706", "#fffbeb"),
    "Low": ("#16a34a", "#f0fdf4"),
}


def _bed_svg(color: str, glow: str, size: int = 22) -> str:
    return (
        f'<svg width="{size}" height="{int(size * 0.72)}" viewBox="0 0 28 20" fill="none" '
        f'style="filter:drop-shadow(0 0 4px {glow});display:block;margin:0 auto;">'
        f'<path d="M2 15V5C2 4.45 2.45 4 3 4H4.5C5.05 4 5.5 4.45 5.5 5V10H24C25.1 10 26 10.9 26 12V15H24V13.5H4V15H2Z" fill="{color}"/>'
        f'<rect x="7" y="6.2" width="5.2" height="2.8" rx="1.2" fill="{color}" opacity="0.9"/>'
        f'<rect x="13.5" y="6.8" width="11.5" height="2.2" rx="1" fill="{color}" opacity="0.72"/>'
        f'<rect x="2" y="15" width="2.2" height="3" rx="0.6" fill="{color}"/>'
        f'<rect x="23.8" y="15" width="2.2" height="3" rx="0.6" fill="{color}"/>'
        f"</svg>"
    )


def render_svg_bed_grid_html(
    bed_slots: list[dict[str, Any]],
    title: str = "Bed Availability",
    compact: bool = True,
) -> str:
    counts = {"Available": 0, "Occupied": 0, "Critical": 0, "Overflow Open": 0}
    for slot in bed_slots:
        st_name = slot["status"]
        if st_name == "High-Acuity":
            counts["Occupied"] += 1
        elif st_name in counts:
            counts[st_name] += 1

    # Display cleanly in a 10-column grid (cap compact view at 45 icons for crisp layout)
    display_slots = bed_slots[:45] if (compact and len(bed_slots) > 45) else bed_slots[:60]
    icon_size = 20 if compact else 25

    icons_html = []
    for slot in display_slots:
        style = BED_STATUS_STYLES.get(slot["status"], BED_STATUS_STYLES["Occupied"])
        label_html = (
            ""
            if compact
            else f'<div style="font-size:0.64rem;color:{style["text"]};margin-top:2px;font-weight:600;">{slot["bed_id"]}</div>'
        )
        icons_html.append(
            f'<div title="{slot["bed_id"]} • {slot["status"]}" style="text-align:center;padding:{2 if compact else 4}px 1px;">'
            f'{_bed_svg(style["color"], style["glow"], size=icon_size)}{label_html}</div>'
        )

    legend_rows = [
        ("Available", "#22c55e", counts["Available"]),
        ("Occupied", "#f59e0b", counts["Occupied"]),
        ("Critical", "#ef4444", counts["Critical"]),
    ]
    if counts["Overflow Open"] > 0:
        legend_rows.append(("Overflow", "#14b8a6", counts["Overflow Open"]))

    legend_html = "".join(
        f'<div style="display:flex;align-items:center;gap:7px;margin-bottom:6px;font-size:0.78rem;color:#cbd5e1;">'
        f'<span style="width:9px;height:9px;border-radius:50%;background:{col};'
        f'box-shadow:0 0 6px {col};display:inline-block;flex-shrink:0;"></span>'
        f'<span>{lbl}<br><strong style="color:#f8fafc;">({cnt})</strong></span></div>'
        for lbl, col, cnt in legend_rows
    )

    bed_icon = (
        '<svg width="18" height="14" viewBox="0 0 28 20" fill="none" style="vertical-align:middle;margin-right:6px;">'
        '<path d="M2 15V5C2 4.45 2.45 4 3 4H4.5C5.05 4 5.5 4.45 5.5 5V10H24C25.1 10 26 10.9 26 12V15H24V13.5H4V15H2Z" fill="#38bdf8"/>'
        '<rect x="7" y="6.2" width="5.2" height="2.8" rx="1.2" fill="#38bdf8"/></svg>'
    )

    return (
        f'<div class="cockpit-panel" style="padding:0.9rem 1.05rem;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
        f'<div style="font-size:0.95rem;font-weight:700;color:#f8fafc;">{bed_icon}{title}</div>'
        f'<span style="font-size:0.72rem;color:#64748b;font-weight:600;">Live Bed Grid • {len(bed_slots)} Bays</span>'
        f"</div>"
        f'<div style="display:flex;gap:12px;align-items:center;">'
        f'<div style="flex:1;display:grid;grid-template-columns:repeat(10, minmax(0, 1fr));gap:{4 if compact else 7}px;">'
        f'{"".join(icons_html)}'
        f"</div>"
        f'<div style="width:88px;border-left:1px solid rgba(56,189,248,0.16);padding-left:10px;">{legend_html}</div>'
        f"</div></div>"
    )


def render_bed_grid_html(bed_slots: list[dict[str, Any]], title: str = "Live-Style ER Bed Grid") -> str:
    return render_svg_bed_grid_html(bed_slots, title=title, compact=False)


def render_circular_risk_ring_html(prob_pct: float) -> str:
    pct = max(0.0, min(100.0, float(prob_pct)))
    radius = 30
    circumference = 2 * 3.1415926 * radius
    dash_offset = circumference * (1.0 - pct / 100.0)

    if pct >= 70.0:
        ring_color, pill_bg, pill_border, pill_text, risk_label = (
            "#ef4444", "rgba(239, 68, 68, 0.22)", "rgba(248, 113, 113, 0.55)", "#fecaca", "Very High Risk"
        )
    elif pct >= 40.0:
        ring_color, pill_bg, pill_border, pill_text, risk_label = (
            "#f59e0b", "rgba(245, 158, 11, 0.20)", "rgba(251, 191, 36, 0.5)", "#fde68a", "Elevated Risk"
        )
    else:
        ring_color, pill_bg, pill_border, pill_text, risk_label = (
            "#22c55e", "rgba(34, 197, 94, 0.20)", "rgba(74, 222, 128, 0.5)", "#bbf7d0", "Low Risk"
        )

    return (
        f'<div style="margin-top:0.55rem;">'
        f'<div style="font-size:0.78rem;font-weight:700;color:#e2e8f0;margin-bottom:0.35rem;">'
        f'Gridlock Prediction <span style="font-weight:500;color:#94a3b8;">(Next 4 Hours)</span></div>'
        f'<div style="display:flex;align-items:center;gap:12px;">'
        f'<svg width="74" height="74" viewBox="0 0 76 76" style="flex-shrink:0;">'
        f'<circle cx="38" cy="38" r="{radius}" stroke="rgba(148,163,184,0.18)" stroke-width="7" fill="none"/>'
        f'<circle cx="38" cy="38" r="{radius}" stroke="{ring_color}" stroke-width="7" fill="none" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{dash_offset:.1f}" '
        f'transform="rotate(-90 38 38)" style="filter:drop-shadow(0 0 6px {ring_color});"/>'
        f'<text x="38" y="42" text-anchor="middle" fill="#f8fafc" font-size="15" font-weight="800" '
        f'font-family="Inter, Segoe UI, sans-serif">{pct:.0f}%</text>'
        f"</svg>"
        f'<span style="background:{pill_bg};border:1px solid {pill_border};color:{pill_text};'
        f'font-size:0.78rem;font-weight:700;padding:5px 12px;border-radius:8px;white-space:nowrap;">'
        f"{risk_label}</span></div></div>"
    )


def render_patient_table_html(
    patient_cards: list[dict[str, Any]],
    max_rows: int = 4,
    title: str = "Patient Activity",
    is_real_patients: bool = True,
) -> str:
    rows_html = []
    for card in patient_cards[:max_rows]:
        bg_b, fg_b = ACUITY_BADGES.get(card["acuity"], ("#334155", "#f8fafc"))
        rows_html.append(
            f'<tr style="border-top:1px solid rgba(56,189,248,0.10);">'
            f'<td style="padding:7px 6px;font-weight:700;color:#e2e8f0;font-size:0.79rem;">{card["patient_id"]}</td>'
            f'<td style="padding:7px 6px;">'
            f'<span style="background:{bg_b};color:{fg_b};font-size:0.67rem;font-weight:700;'
            f'padding:2px 8px;border-radius:999px;display:inline-block;">{card["acuity"]}</span></td>'
            f'<td style="padding:7px 6px;color:#cbd5e1;font-size:0.78rem;">{card["status"]}</td>'
            f'<td style="padding:7px 6px;color:#94a3b8;font-size:0.78rem;text-align:right;font-weight:600;">{card["slot"]}</td>'
            f"</tr>"
        )

    source_badge = (
        '<span style="font-size:0.68rem;color:#4ade80;background:rgba(22,163,74,0.18);'
        'border:1px solid rgba(74,222,128,0.35);padding:2px 7px;border-radius:6px;">Member 1 Real Records</span>'
        if is_real_patients
        else '<span style="font-size:0.68rem;color:#94a3b8;">Scenario Layer</span>'
    )

    return (
        f'<div class="cockpit-panel" style="padding:0.9rem 1.05rem;height:100%;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
        f'<span style="font-size:0.95rem;font-weight:700;color:#f8fafc;">👥 {title}</span>'
        f"{source_badge}"
        f"</div>"
        f'<table style="width:100%;border-collapse:collapse;">'
        f'<thead><tr style="color:#64748b;font-size:0.71rem;text-transform:uppercase;letter-spacing:0.04em;">'
        f'<th style="text-align:left;padding:4px 6px;">Patient ID</th>'
        f'<th style="text-align:left;padding:4px 6px;">Acuity</th>'
        f'<th style="text-align:left;padding:4px 6px;">Admission &amp; Diagnosis</th>'
        f'<th style="text-align:right;padding:4px 6px;">Bay</th>'
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def render_key_insights_html(
    input_features: dict[str, Any],
    metrics: dict[str, Any],
    kpis: dict[str, Any],
) -> str:
    occ = metrics["er_occupancy_pct"]
    prob_pct = metrics["gridlock_prob"] * 100.0
    active_pts = metrics["active_patients"]

    line1 = (
        f"Active census at <b>{active_pts} patients</b> ({metrics['occupancy_pct_135']:.1f}% of 135-bed hospital proxy; "
        f"<b>{occ:.0f}%</b> under {metrics['total_beds']}-bed ER wing)."
    )
    if occ >= GRIDLOCK_THRESHOLD_PCT or prob_pct >= 70.0:
        line2 = f"ER wing at <b>{occ:.0f}% occupancy</b> with <b>{prob_pct:.0f}%</b> 4-hr gridlock risk — breach imminent."
        line3 = "Open overflow bays (+10 beds) and expedite inpatient transfers to relieve ER pressure."
    elif occ >= 75.0 or prob_pct >= 40.0:
        line2 = f"Census elevated at <b>{occ:.0f}%</b> — 4-hr ML gridlock probability at <b>{prob_pct:.0f}%</b>."
        line3 = "Pre-alert floor charge nurses and prioritize rapid-discharge candidates."
    else:
        line2 = f"ER capacity stable at <b>{occ:.0f}%</b> with <b>{metrics['available_beds']}</b> open bays."
        line3 = f"Standard triage flow maintained; historical peak occurs around {kpis['peak_day_name']} {kpis['peak_hour']:02d}:00."

    icon_trend = (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" style="flex-shrink:0;margin-top:2px;">'
        '<path d="M3 17L9 11L13 15L21 7M21 7H15M21 7V13" stroke="#38bdf8" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    icon_warn = (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" style="flex-shrink:0;margin-top:2px;">'
        '<path d="M12 3L22 20H2L12 3Z" stroke="#f59e0b" stroke-width="2" stroke-linejoin="round"/>'
        '<path d="M12 9V13M12 16.5H12.01" stroke="#f59e0b" stroke-width="2.2" stroke-linecap="round"/></svg>'
    )
    icon_check = (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" style="flex-shrink:0;margin-top:2px;">'
        '<circle cx="12" cy="12" r="9" stroke="#22c55e" stroke-width="2"/>'
        '<path d="M8.5 12.2L10.8 14.5L15.8 9.5" stroke="#22c55e" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )

    return (
        f'<div class="cockpit-panel" style="padding:0.9rem 1.05rem;height:100%;">'
        f'<div style="font-size:0.95rem;font-weight:700;color:#f8fafc;margin-bottom:0.65rem;">💡 Key Insights</div>'
        f'<div style="display:flex;flex-direction:column;gap:11px;font-size:0.8rem;color:#cbd5e1;line-height:1.45;">'
        f'<div style="display:flex;gap:10px;align-items:flex-start;">{icon_trend}<div>{line1}</div></div>'
        f'<div style="display:flex;gap:10px;align-items:flex-start;">{icon_warn}<div>{line2}</div></div>'
        f'<div style="display:flex;gap:10px;align-items:flex-start;">{icon_check}<div>{line3}</div></div>'
        f"</div></div>"
    )


def plot_er_occupancy_trend_cockpit(
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    height: int = 210,
) -> go.Figure:
    hist = history_df.tail(7).copy()
    fut = future_df.copy()

    def _fmt_hr(frame: pd.DataFrame) -> list[str]:
        if "timestamp" in frame.columns and pd.api.types.is_datetime64_any_dtype(frame["timestamp"]):
            return frame["timestamp"].dt.strftime("%I%p").str.lstrip("0").tolist()
        return [f"{int(h):02d}:00" for h in frame["hour"]]

    hist_x = _fmt_hr(hist)
    fut_x = _fmt_hr(fut)
    if len(set(hist_x)) < len(hist_x):
        hist_x = [f"T-{len(hist) - 1 - i}h" if i < len(hist) - 1 else "Now" for i in range(len(hist))]
        fut_x = ["Now"] + [f"+{i}h" for i in range(1, len(fut))]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_x,
            y=hist["er_occupancy_pct"],
            mode="lines+markers",
            name="Actual",
            line=dict(color="#22d3ee", width=3.0),
            marker=dict(size=7, color="#22d3ee", line=dict(color="#ecfeff", width=1)),
            fill="tozeroy",
            fillcolor="rgba(34, 211, 238, 0.10)",
            hovertemplate="<b>%{x}</b><br>Actual Occupancy: <b>%{y:.1f}%</b><extra></extra>",
        )
    )

    if len(fut) > 1:
        fig.add_trace(
            go.Scatter(
                x=fut_x,
                y=fut["er_occupancy_pct"],
                mode="lines+markers",
                name="Prediction",
                line=dict(color="#a855f7", width=3.0, dash="dash"),
                marker=dict(size=6, color="#c084fc"),
                hovertemplate="<b>%{x}</b><br>4-Hr Horizon: <b>%{y:.1f}%</b><extra></extra>",
            )
        )

    peak_y = float(hist["er_occupancy_pct"].iloc[-1])
    peak_x = hist_x[-1]
    if len(fut) > 1 and float(fut["er_occupancy_pct"].max()) > peak_y:
        f_idx = int(fut["er_occupancy_pct"].to_numpy().argmax())
        peak_y = float(fut["er_occupancy_pct"].iloc[f_idx])
        peak_x = fut_x[f_idx]

    badge_bg = "#dc2626" if peak_y >= GRIDLOCK_THRESHOLD_PCT else ("#d97706" if peak_y >= 78 else "#0891b2")
    fig.add_vline(x=peak_x, line_dash="dot", line_color="rgba(226, 232, 240, 0.45)", line_width=1.4)
    fig.add_annotation(
        x=peak_x,
        y=min(104, peak_y + 10),
        text=f"<b>{peak_y:.0f}%</b>",
        showarrow=False,
        font=dict(color="#ffffff", size=11),
        bgcolor=badge_bg,
        bordercolor="rgba(255,255,255,0.35)",
        borderwidth=1,
        borderpad=4,
    )

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", family="Inter, Segoe UI, sans-serif", size=11),
        margin=dict(l=38, r=14, t=24, b=26),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=dict(gridcolor="rgba(56,189,248,0.08)", zeroline=False),
        yaxis=dict(range=[0, 114], tickvals=[0, 25, 50, 75, 100], ticksuffix="%", gridcolor="rgba(56,189,248,0.12)", zeroline=False),
    )
    return fig


def render_patient_cards_html(
    patient_cards: list[dict[str, Any]],
    header_title: str = "ER Patient Activity",
    columns: int = 2,
    is_real_patients: bool = True,
) -> str:
    card_blocks = []
    for card in patient_cards:
        bg_badge, fg_badge = ACUITY_BADGES.get(card["acuity"], ("#334155", "#f1f5f9"))
        left_border = (
            "#ef4444"
            if card["acuity"] == "Critical"
            else ("#f97316" if card["acuity"] == "High" else ("#f59e0b" if card["acuity"] == "Moderate" else "#22d3ee"))
        )
        card_blocks.append(
            f'<div style="background:rgba(9, 22, 43, 0.88);border:1px solid rgba(56, 189, 248, 0.18);'
            f'border-left:4px solid {left_border};border-radius:10px;padding:0.65rem 0.8rem;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.22rem;">'
            f'<span style="font-weight:700;font-size:0.86rem;color:#f8fafc;">{card["patient_id"]} '
            f'<span style="font-weight:500;color:#94a3b8;font-size:0.76rem;">· {card["slot"]}</span></span>'
            f'<span style="background:{bg_badge};color:{fg_badge};font-size:0.66rem;font-weight:700;'
            f'padding:2px 8px;border-radius:999px;">{card["acuity"].upper()}</span></div>'
            f'<div style="font-size:0.8rem;color:#e2e8f0;font-weight:500;">{card["status"]}</div>'
            f'<div style="font-size:0.72rem;color:#94a3b8;margin-top:0.12rem;">{card["context"]}</div></div>'
        )

    tag = "Member 1 Real Cleaned Patient Records" if is_real_patients else "Synthetic Scenario Layer"
    return (
        f'<div class="cockpit-panel" style="padding:0.95rem 1.05rem;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.7rem;">'
        f'<span style="font-weight:700;font-size:0.96rem;color:#f8fafc;">🩺 {header_title}</span>'
        f'<span style="font-size:0.7rem;color:#4ade80;background:rgba(22,163,74,0.18);border:1px solid rgba(74,222,128,0.35);'
        f'padding:2px 8px;border-radius:6px;">{tag}</span></div>'
        f'<div style="display:grid;grid-template-columns:repeat({columns}, minmax(0, 1fr));gap:8px;">'
        f'{"".join(card_blocks)}</div></div>'
    )


def render_patient_flow_pipeline_html(metrics: dict[str, Any], input_features: dict[str, Any]) -> str:
    admissions = int(round(float(input_features["admissions_count"])))
    active = int(metrics["active_patients"])
    open_beds = int(metrics["available_beds"])
    ed_min = float(metrics["avg_wait_time_min"])

    steps = [
        ("Hourly Admissions", f"{admissions}", "new arrivals/hr", "#22d3ee"),
        ("Avg ER Duration", f"{ed_min:.0f}m", "reg-to-exit", "#f59e0b"),
        ("Active Census", f"{active}", f"{metrics['er_occupancy_pct']:.1f}% ER occ", "#38bdf8"),
        ("135-Bed Proxy", f"{metrics['occupancy_pct_135']:.1f}%", "Member 1 raw", "#a855f7"),
        ("Open ER Bays", f"{open_beds}", f"of {metrics['total_beds']} beds", "#22c55e"),
    ]
    nodes = []
    for i, (label, val, sub, color) in enumerate(steps):
        arrow = '<div style="color:#38bdf8;opacity:0.5;font-size:1.15rem;font-weight:700;align-self:center;">→</div>' if i < len(steps) - 1 else ""
        nodes.append(
            f'<div style="flex:1;min-width:110px;background:rgba(8,20,40,0.88);border:1px solid rgba(56,189,248,0.18);'
            f'border-top:3px solid {color};border-radius:10px;padding:0.6rem 0.7rem;text-align:center;">'
            f'<div style="font-size:0.7rem;text-transform:uppercase;color:#94a3b8;letter-spacing:0.05em;">{label}</div>'
            f'<div style="font-size:1.38rem;font-weight:800;color:#f8fafc;margin:2px 0;">{val}</div>'
            f'<div style="font-size:0.72rem;color:#cbd5e1;">{sub}</div></div>{arrow}'
        )
    return (
        f'<div class="cockpit-panel" style="padding:0.85rem 1rem;margin-bottom:0.9rem;">'
        f'<div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.08em;color:#22d3ee;font-weight:700;margin-bottom:0.55rem;">'
        f"LIVE ER PATIENT FLOW PIPELINE (MEMBER 1 REAL CENSUS)</div>"
        f'<div style="display:flex;gap:8px;align-items:stretch;flex-wrap:wrap;">{"".join(nodes)}</div></div>'
    )


def plot_arrival_trend(
    history_df: pd.DataFrame,
    highlight_trauma: bool = False,
    title: str = "Patient Arrival & Active Census Trend",
) -> go.Figure:
    df_p = history_df.copy()
    x_vals = df_p["timestamp"].dt.strftime("%b %d %H:%M") if "timestamp" in df_p.columns else [str(i) for i in range(len(df_p))]

    fig = go.Figure()
    line_color = "#f97316" if highlight_trauma else "#22d3ee"
    fill_color = "rgba(249, 115, 22, 0.18)" if highlight_trauma else "rgba(34, 211, 238, 0.14)"

    fig.add_trace(
        go.Bar(
            x=x_vals,
            y=df_p["admissions_count"],
            name="Hourly Admissions",
            marker_color=line_color,
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=df_p["active_patients"],
            mode="lines+markers",
            name="Active Patients",
            yaxis="y2",
            line=dict(color="#38bdf8", width=2.5),
            fill="tozeroy",
            fillcolor=fill_color,
        )
    )

    if "arrival_cluster" in df_p.columns:
        trauma_mask = df_p["arrival_cluster"] == 1
        if trauma_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=x_vals[trauma_mask],
                    y=df_p.loc[trauma_mask, "active_patients"],
                    mode="markers",
                    name="Cluster 1: Trauma Surge",
                    yaxis="y2",
                    marker=dict(color="#f97316", size=12, symbol="diamond", line=dict(color="#fff7ed", width=1.5)),
                )
            )

    _apply_theme(fig, title, height=340)
    fig.update_layout(
        yaxis=dict(title="Hourly Admissions", gridcolor="rgba(56,189,248,0.1)"),
        yaxis2=dict(title="Active Patients", overlaying="y", side="right", showgrid=False),
    )
    fig.update_xaxes(tickangle=-25)
    return fig


def plot_four_hour_forecast(
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    gridlock_prob: float,
    title: str = "Four-Hour ER Occupancy & Gridlock Forecast",
) -> go.Figure:
    hist = history_df.copy()
    fut = future_df.copy()
    hist_x = hist["timestamp"].dt.strftime("%b %d %H:%M").tolist()
    fut_x = fut["timestamp"].dt.strftime("%b %d %H:%M").tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_x,
            y=hist["er_occupancy_pct"],
            mode="lines+markers",
            name="Actual Occupancy (%)",
            line=dict(color="#22d3ee", width=2.8),
            fill="tozeroy",
            fillcolor="rgba(34, 211, 238, 0.12)",
        )
    )
    if len(fut) > 1:
        fig.add_trace(
            go.Scatter(
                x=fut_x,
                y=fut["er_occupancy_pct"],
                mode="lines+markers",
                name="4-Hour Lookahead (%)",
                line=dict(color="#a855f7", width=3.0, dash="dash"),
                marker=dict(size=8, symbol="circle-open", line=dict(width=2.5, color="#c084fc")),
            )
        )
    fig.add_hline(
        y=GRIDLOCK_THRESHOLD_PCT,
        line_dash="dot",
        line_color="#ef4444",
        annotation_text=f"90% Gridlock Threshold  |  ML 4-Hr Risk: {gridlock_prob * 100:.1f}%",
        annotation_position="top left",
        annotation_font=dict(color="#fca5a5", size=12),
    )
    _apply_theme(fig, title, height=350)
    fig.update_yaxes(title="ER Bed Occupancy (%)", range=[0, 108])
    fig.update_xaxes(title="Timeline (Actual → Next 4 Hours)", tickangle=-25)
    return fig


def plot_intervention_comparison(before_metrics: dict[str, Any], after_metrics: dict[str, Any]) -> go.Figure:
    categories = ["ER Occupancy (%)", "4-Hr Gridlock Risk (%)", "Open ER Beds (×2)", "Predicted LOS (hrs)"]
    before_vals = [
        before_metrics["er_occupancy_pct"],
        round(before_metrics["gridlock_prob"] * 100.0, 1),
        before_metrics["available_beds"] * 2.0,
        before_metrics["predicted_los"],
    ]
    after_vals = [
        after_metrics["er_occupancy_pct"],
        round(after_metrics["gridlock_prob"] * 100.0, 1),
        after_metrics["available_beds"] * 2.0,
        after_metrics["predicted_los"],
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Before Intervention (Stage 5)", x=categories, y=before_vals, marker_color="#ef4444", text=[f"{v:.1f}" for v in before_vals], textposition="outside"))
    fig.add_trace(go.Bar(name="After What-If Intervention (Stage 6)", x=categories, y=after_vals, marker_color="#14b8a6", text=[f"{v:.1f}" for v in after_vals], textposition="outside"))
    _apply_theme(fig, "Before vs. After Capacity Intervention Impact", height=350)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, max(before_vals + after_vals + [100]) * 1.18])
    return fig


# --- 3D Isometric ER Ward SVG & Sidebar Night Hospital SVG ---
def _iso_pt(gx: float, gy: float, gz: float = 0.0, ox: float = 230.0, oy: float = 76.0) -> tuple[float, float]:
    return ox + (gx - gy) * 28.0, oy + (gx + gy) * 15.0 - gz * 16.0


def _poly(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _iso_box(gx: float, gy: float, dx: float, dy: float, dz: float, top_fill: str, left_fill: str, right_fill: str, stroke: str = "rgba(148,163,184,0.22)", glow: str = "") -> str:
    p000, p100, p110, p010 = _iso_pt(gx, gy, 0), _iso_pt(gx + dx, gy, 0), _iso_pt(gx + dx, gy + dy, 0), _iso_pt(gx, gy + dy, 0)
    p001, p101, p111, p011 = _iso_pt(gx, gy, dz), _iso_pt(gx + dx, gy, dz), _iso_pt(gx + dx, gy + dy, dz), _iso_pt(gx, gy + dy, dz)
    filt = f' style="filter:drop-shadow(0 0 6px {glow});"' if glow else ""
    return (
        f"<g{filt}>"
        f'<polygon points="{_poly([p010, p110, p111, p011])}" fill="{left_fill}" stroke="{stroke}" stroke-width="0.6"/>'
        f'<polygon points="{_poly([p100, p110, p111, p101])}" fill="{right_fill}" stroke="{stroke}" stroke-width="0.6"/>'
        f'<polygon points="{_poly([p001, p101, p111, p011])}" fill="{top_fill}" stroke="{stroke}" stroke-width="0.7"/>'
        f"</g>"
    )


def _iso_bed(gx: float, gy: float, status: str) -> str:
    palette = {
        "Available": ("#34d399", "#059669", "#047857", "rgba(52,211,153,0.65)", "#a7f3d0"),
        "Overflow Open": ("#2dd4bf", "#0d9488", "#0f766e", "rgba(45,212,191,0.7)", "#99f6e4"),
        "Occupied": ("#38bdf8", "#0284c7", "#0369a1", "rgba(56,189,248,0.55)", "#bae6fd"),
        "High-Acuity": ("#fbbf24", "#d97706", "#b45309", "rgba(251,191,36,0.65)", "#fef3c7"),
        "Critical": ("#f87171", "#dc2626", "#991b1b", "rgba(239,68,68,0.85)", "#fee2e2"),
    }
    top_c, left_c, right_c, glow_c, pillow_c = palette.get(status, palette["Occupied"])
    f_pts = [_iso_pt(gx - 0.08, gy - 0.08, 0.01), _iso_pt(gx + 0.96, gy - 0.08, 0.01), _iso_pt(gx + 0.96, gy + 0.62, 0.01), _iso_pt(gx - 0.08, gy + 0.62, 0.01)]
    return (
        f'<polygon points="{_poly(f_pts)}" fill="{glow_c}" opacity="0.22"/>'
        + _iso_box(gx, gy, 0.86, 0.52, 0.30, top_c, left_c, right_c, stroke="rgba(255,255,255,0.28)", glow=glow_c)
        + _iso_box(gx + 0.07, gy + 0.08, 0.22, 0.36, 0.40, pillow_c, top_c, left_c, stroke="rgba(255,255,255,0.35)")
        + _iso_box(gx, gy + 0.02, 0.06, 0.48, 0.54, "#cbd5e1", "#475569", "#334155")
    )


def render_isometric_er_ward_svg(bed_slots: list[dict[str, Any]], stage: int, occupancy_pct: float) -> str:
    n_vis = 16
    if len(bed_slots) >= n_vis:
        step = len(bed_slots) / n_vis
        vis_statuses = [bed_slots[min(len(bed_slots) - 1, int(i * step))]["status"] for i in range(n_vis)]
    else:
        vis_statuses = [s["status"] for s in bed_slots] + ["Available"] * max(0, n_vis - len(bed_slots))
    vis_statuses = list(reversed(vis_statuses))

    fl_pts = [_iso_pt(0, 0), _iso_pt(6.8, 0), _iso_pt(6.8, 6.4), _iso_pt(0, 6.4)]
    fl_left = [_iso_pt(0, 6.4, 0), _iso_pt(6.8, 6.4, 0), _iso_pt(6.8, 6.4, -0.35), _iso_pt(0, 6.4, -0.35)]
    fl_right = [_iso_pt(6.8, 0, 0), _iso_pt(6.8, 6.4, 0), _iso_pt(6.8, 6.4, -0.35), _iso_pt(6.8, 0, -0.35)]
    wall_l = [_iso_pt(0, 0, 0), _iso_pt(0, 6.4, 0), _iso_pt(0, 6.4, 1.35), _iso_pt(0, 0, 1.35)]
    wall_r = [_iso_pt(0, 0, 0), _iso_pt(6.8, 0, 0), _iso_pt(6.8, 0, 1.35), _iso_pt(0, 0, 1.35)]

    grid_lines = []
    for i in range(1, 7):
        a, b = _iso_pt(i, 0, 0.01), _iso_pt(i, 6.4, 0.01)
        grid_lines.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="rgba(56,189,248,0.11)" stroke-width="0.8"/>')
        c, d = _iso_pt(0, i, 0.01), _iso_pt(6.8, i, 0.01)
        grid_lines.append(f'<line x1="{c[0]:.1f}" y1="{c[1]:.1f}" x2="{d[0]:.1f}" y2="{d[1]:.1f}" stroke="rgba(56,189,248,0.11)" stroke-width="0.8"/>')

    er_pos = _iso_pt(0.05, 1.35, 1.15)
    er_sign = (
        f'<g transform="translate({er_pos[0]:.1f},{er_pos[1]:.1f}) skewY(-27)">'
        '<rect x="-20" y="-11" width="40" height="20" rx="4" fill="#dc2626" stroke="#fca5a5" stroke-width="1" '
        'style="filter:drop-shadow(0 0 8px rgba(239,68,68,0.9));"/>'
        '<text x="0" y="3" text-anchor="middle" fill="#ffffff" font-size="11" font-weight="800" font-family="Inter, Segoe UI, sans-serif">ER</text></g>'
    )

    surge_active = stage in (3, 4, 5) or occupancy_pct >= 88.0
    amb_pos = _iso_pt(5.5, 0.2, 0.55)
    surge_glow = (
        f'<ellipse cx="{amb_pos[0]:.1f}" cy="{amb_pos[1]:.1f}" rx="56" ry="34" fill="url(#surgeGrad)" opacity="{0.88 if stage >= 5 else 0.65}"/>'
        if surge_active
        else f'<ellipse cx="{amb_pos[0]:.1f}" cy="{amb_pos[1]:.1f}" rx="48" ry="26" fill="url(#calmGrad)" opacity="0.45"/>'
    )

    nurse_station = (
        _iso_box(2.5, 2.7, 1.6, 0.75, 0.55, "#1e3a5f", "#0f2544", "#0a1930", stroke="rgba(56,189,248,0.45)", glow="rgba(56,189,248,0.35)")
        + _iso_box(2.75, 2.95, 0.22, 0.14, 0.78, "#22d3ee", "#0891b2", "#0e7490", glow="rgba(34,211,238,0.7)")
        + _iso_box(3.55, 2.95, 0.22, 0.14, 0.78, "#22d3ee", "#0891b2", "#0e7490", glow="rgba(34,211,238,0.7)")
    )

    bed_coords = [
        (0.8, 0.6), (2.1, 0.6), (3.6, 0.6), (5.0, 0.6),
        (0.8, 1.55), (2.1, 1.55), (3.6, 1.55), (5.0, 1.55),
        (0.8, 3.95), (2.1, 3.95), (3.6, 3.95), (5.0, 3.95),
        (0.8, 5.05), (2.1, 5.05), (3.6, 5.05), (5.0, 5.05),
    ]
    ordered = sorted(zip(bed_coords, vis_statuses), key=lambda item: item[0][0] + item[0][1])
    upper_beds = "".join(_iso_bed(x, y, st) for (x, y), st in ordered if y < 2.5)
    lower_beds = "".join(_iso_bed(x, y, st) for (x, y), st in ordered if y >= 2.5)

    stage_label_color = "#ef4444" if stage == 5 else ("#f97316" if stage in (3, 4) else "#22d3ee")
    wing_tag = (
        "TRAUMA BAY SURGE ACTIVE"
        if stage in (3, 4)
        else ("CRITICAL GRIDLOCK — BAYS FULL" if stage == 5 else ("OVERFLOW CAPACITY OPEN" if stage == 6 else "WARD CAPACITY NOMINAL"))
    )

    return (
        '<div style="background:radial-gradient(ellipse at center, rgba(14,37,68,0.65) 0%, rgba(5,14,29,0.92) 85%);'
        'border:1px solid rgba(56,189,248,0.22);border-radius:12px;padding:6px;position:relative;overflow:hidden;">'
        '<svg viewBox="0 0 460 248" width="100%" style="display:block;max-height:228px;"><defs>'
        '<linearGradient id="floorGrad" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#0f2544"/><stop offset="100%" stop-color="#08162b"/></linearGradient>'
        '<linearGradient id="wallL" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#17345a"/><stop offset="100%" stop-color="#0b1d36"/></linearGradient>'
        '<linearGradient id="wallR" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#1d3f6b"/><stop offset="100%" stop-color="#0d2240"/></linearGradient>'
        '<radialGradient id="surgeGrad"><stop offset="0%" stop-color="#ef4444" stop-opacity="0.85"/><stop offset="100%" stop-color="#ef4444" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="calmGrad"><stop offset="0%" stop-color="#14b8a6" stop-opacity="0.65"/><stop offset="100%" stop-color="#14b8a6" stop-opacity="0"/></radialGradient>'
        "</defs>"
        f'<polygon points="{_poly(wall_l)}" fill="url(#wallL)" stroke="rgba(56,189,248,0.24)" stroke-width="0.9"/>'
        f'<polygon points="{_poly(wall_r)}" fill="url(#wallR)" stroke="rgba(56,189,248,0.24)" stroke-width="0.9"/>'
        f'<polygon points="{_poly(fl_left)}" fill="#071325" stroke="rgba(56,189,248,0.22)" stroke-width="0.7"/>'
        f'<polygon points="{_poly(fl_right)}" fill="#050e1c" stroke="rgba(56,189,248,0.22)" stroke-width="0.7"/>'
        f'<polygon points="{_poly(fl_pts)}" fill="url(#floorGrad)" stroke="rgba(56,189,248,0.35)" stroke-width="1"/>'
        f'{"".join(grid_lines)}{surge_glow}{er_sign}{upper_beds}{nurse_station}{lower_beds}'
        f'<rect x="10" y="218" width="192" height="22" rx="6" fill="rgba(5,14,29,0.82)" stroke="{stage_label_color}" stroke-width="0.9"/>'
        f'<circle cx="22" cy="229" r="4" fill="{stage_label_color}"/>'
        f'<text x="32" y="233" fill="#e2e8f0" font-size="9.5" font-weight="700" font-family="Inter, Segoe UI, sans-serif">{wing_tag}</text>'
        "</svg></div>"
    )


def render_sidebar_hospital_svg() -> str:
    windows = []
    for col in range(6):
        for row in range(5):
            lit = (col + row) % 3 != 0
            windows.append(f'<rect x="{58 + col * 15}" y="{42 + row * 12}" width="9" height="6" rx="1" fill="{"#38bdf8" if lit else "#132a47"}" opacity="{"0.78" if lit else "0.5"}"/>')
    for col in range(3):
        for row in range(4):
            lit = (col + row) % 2 == 0
            windows.append(f'<rect x="{18 + col * 11}" y="{58 + row * 11}" width="6" height="5" rx="1" fill="{"#22d3ee" if lit else "#132a47"}" opacity="0.65"/>')
            windows.append(f'<rect x="{156 + col * 11}" y="{62 + row * 10}" width="6" height="5" rx="1" fill="{"#22d3ee" if lit else "#132a47"}" opacity="0.65"/>')
    return (
        '<div style="margin-top:0.85rem;text-align:center;">'
        '<svg viewBox="0 0 210 124" width="100%" style="display:block;border-radius:10px;"><defs>'
        '<linearGradient id="skyG" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#050e1d" stop-opacity="0"/><stop offset="100%" stop-color="#0a1f3d" stop-opacity="0.95"/></linearGradient>'
        '<linearGradient id="bldgG" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#173860"/><stop offset="100%" stop-color="#08162b"/></linearGradient>'
        "</defs>"
        '<rect width="210" height="124" fill="url(#skyG)"/>'
        '<rect x="12" y="50" width="40" height="62" rx="2" fill="#0d2240" stroke="rgba(56,189,248,0.28)" stroke-width="0.9"/>'
        '<rect x="50" y="28" width="102" height="84" rx="3" fill="url(#bldgG)" stroke="rgba(56,189,248,0.45)" stroke-width="1"/>'
        '<rect x="150" y="54" width="46" height="58" rx="2" fill="#0d2240" stroke="rgba(56,189,248,0.28)" stroke-width="0.9"/>'
        '<rect x="97" y="10" width="8" height="18" rx="1.5" fill="#22d3ee" style="filter:drop-shadow(0 0 6px #22d3ee);"/>'
        '<rect x="92" y="15" width="18" height="8" rx="1.5" fill="#22d3ee" style="filter:drop-shadow(0 0 6px #22d3ee);"/>'
        f'{"".join(windows)}'
        '<polyline points="0,114 48,114 60,114 68,100 76,120 84,108 92,114 148,114 158,103 166,121 174,110 182,114 210,114" '
        'fill="none" stroke="#22d3ee" stroke-width="1.8" style="filter:drop-shadow(0 0 5px #22d3ee);"/></svg>'
        '<div style="font-size:0.78rem;font-style:italic;color:#94a3b8;margin-top:4px;line-height:1.35;">'
        "Smarter Decisions.<br>Faster ER Response.</div></div>"
    )
