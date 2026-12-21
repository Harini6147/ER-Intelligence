# Member 3 — Analytics, Visualization & UI Dashboard (`member3_dashboard/`)

> **Role:** Member 3 — Analytics, Visualization & UI Lead  
> **Scope:** Module 4 (Bottleneck Analysis) + High-Tech ER Intelligence Command Cockpit + 6-Stage Step-by-Step Simulation  
> **Integration Status:** **Fully Integrated** with Member 1's processed datasets (`../data/processed/`) and Member 2's trained ML models (`../models/los_model.pkl`, `../models/gridlock_model.pkl`, `../reports/model_metrics.json`).  
> **Repository Isolation:** All Member 3 files live exclusively inside `member3_dashboard/`. **Zero files created by Member 1 or Member 2 were modified.**

---

## 1. Repository Architecture (All 3 Members Integrated)

```text
ER-Intelligence/
├── data/                                   # Member 1 (READ-ONLY — untouched)
│   ├── raw_admissions.csv
│   └── processed/
│       ├── hourly_processed.csv            # 3,097 hourly intervals + K-Means clusters
│       └── patient_cleaned.csv             # 129 real cleaned patient admission records
├── docs/                                   # Member 1 (untouched)
│   └── data_dictionary.md
├── models/                                 # Member 1 & Member 2 (READ-ONLY — untouched)
│   ├── kmeans_model.pkl                    # Member 1 K-Means (K=3)
│   ├── kmeans_scaler.pkl                   # Member 1 StandardScaler
│   ├── los_model.pkl                       # Member 2 RandomForestRegressor
│   └── gridlock_model.pkl                  # Member 2 RandomForestClassifier
├── reports/                                # Member 2 (READ-ONLY — untouched)
│   └── model_metrics.json                  # Live model metrics & validation notes
├── src/                                    # Member 1 & Member 2 scripts (untouched)
│   ├── preprocessing_kmeans.py             # Member 1
│   └── train_models.py                     # Member 2
└── member3_dashboard/                      # <-- All Member 3 deliverables live cleanly here
    ├── README.md                           # This documentation & Demo Playbook
    ├── requirements.txt                    # Dashboard dependencies
    ├── .streamlit/config.toml              # Dark midnight clinical theme
    ├── app.py                              # Unified 7-page ER Intelligence Command Cockpit
    ├── src/
    │   ├── __init__.py
    │   ├── schema.py                       # Read-only Member 1 & Member 2 loader + auto-aligner
    │   ├── bottleneck_eda.py               # Module 4 Bottleneck Analytics + HTML slide exports
    │   ├── simulation.py                   # 6-Stage Next Step engine (real census + real patients)
    │   ├── visualization.py                # 3D Isometric ER Ward SVG, SVG Bed Grid, Risk Ring, Charts
    │   └── fallback_models.py              # Optional local fallback (unused once Member 2 models exist)
    └── outputs/
        └── charts/                         # 8 exported interactive HTML charts for slides
```

---

## 2. Live Integration Summary

### Member 1 Integration (`../data/processed/`)
- **`hourly_processed.csv` (3,097 hourly intervals):** Drives the ER Occupancy Trend, Peak-Hour Heatmap, Arrival Trends, Bottleneck Pressure Map, and all 6 Simulation Stages.
- **`patient_cleaned.csv` (129 cleaned patient records):** Populates **real pseudonymous Patient Activity records** (`PT-{subject_id}`, real `admission_type`, real `diagnosis`, real `ed_duration_min` / `los_hours`) active at each stage's timestamp, plus the Top Diagnoses & Median LOS bottleneck chart.
- **Member 1 K-Means Clusters (`arrival_cluster`):**
  - `-1` → Quiet / No New Arrivals (`2,982` hrs)
  - `0` → Seasonal / Emergency Wave (`96` hrs, 100% emergency, ~1/hr)
  - `1` → Trauma Surge (`12` hrs, 91.7% emergency, 2–3/hr burst, avg ~407 min ED duration)
  - `2` → Steady / Elective Arrivals (`7` hrs, 0% emergency)

### Member 2 Integration (`../models/` & `../reports/`)
- Automatically loads **`../models/los_model.pkl`** (`RandomForestRegressor`) and **`../models/gridlock_model.pkl`** (`RandomForestClassifier`) using the exact 8 agreed features:
  `["hour_of_day", "day_of_week", "admissions_count", "avg_ed_duration_min", "emergency_pct", "occupancy_pct", "active_patients", "arrival_cluster"]`
- Displays Member 2's evaluation metrics from **`../reports/model_metrics.json`** (Accuracy `99.8%`, Precision `88.9%`, Recall `100.0%`, F1 `0.941`, ROC-AUC `1.000` for Gridlock; MAE `208.7h`, RMSE `296.0h`, R² `-0.76` for LOS) along with Member 2's transparent `validation_warning` and `performance_note` on the **About** page.

---

## 3. Features & Visual Highlights

1. **Unified High-Tech Bento `Dashboard`**:
   - Midnight-navy glassmorphism layout with glowing ECG header bar, `● System Online` indicator, and 4 neon progress-bar KPI cards (**ER Occupancy**, **Gridlock Risk (4-Hr ML)**, **Avg ER Duration**, **Predicted LOS**).
   - Always separates **Current ER Occupancy (%)** from **4-Hour ML Gridlock Probability (%)**.
   - **Simulation Scenario Card** with a **live data-driven 3D Isometric ER Ward SVG** (beds & ambulance-bay alert light update dynamically per stage), circular **4-Hr Gridlock Risk Donut Ring**, and `← Previous` / `Next Step →` / `↺ Reset` controls.
   - **ER Occupancy Trend** (cyan Actual + purple dashed 4-hour horizon + red peak callout), miniature glowing **SVG Hospital Bed Grid**, real **Patient Activity** table, **Key Insights**, and interactive **What-If Intervention** (`+5` to `+25` overflow beds slider + live `Current Risk → After Intervention` + `✓ Apply Changes`).
2. **6-Stage Step-by-Step `Simulation`**:
   - **Stage 01 — Baseline Normal Operations** (`Steady / Elective Arrivals`, green bed grid, low risk).
   - **Stage 02 — Incoming Arrival Wave** (`Seasonal / Emergency Wave`, climbing census & arrival trend).
   - **Stage 03 — Trauma Surge Detected** (Member 1 `Cluster 1` highlighted in orange + high-acuity intake).
   - **Stage 04 — ML 4-Hour Gridlock Forecast** (Real pre-breach `86.7%` occ where Member 2's classifier predicts **85.0%** risk before occupancy breaches `93.3%` two hours later).
   - **Stage 05 — Code Blue: Critical ER Gridlock** (Peak real breach `44/45` = `97.8%`, red critical bed grid & boarding queue).
   - **Stage 06 — What-If Intervention (Recovery Scenario)** (`+10` overflow beds lowers occupancy to `80.0%`, visibly slashing Member 2's predicted 4-hour gridlock risk & LOS in a Before/After comparison).
3. **Module 4 `Bottleneck Analysis` & `Analytics`**:
   - Peak-Hour Heatmap, Member 2 Classifier Feature Importance, Cluster vs. ER Duration, Admission Intensity, Bottleneck Pressure Map, Top Patient Diagnoses & LOS, and Occupancy Timeline.
4. **Custom `What-If Scenario` Lab**:
   - Manual feature sliders + 3 one-click presets (**Quiet Baseline**, **Pre-Breach Surge**, **Code Blue Peak**) calling Member 2's live models.
5. **Transparent `About` Page**:
   - Consolidates Member 1's `docs/data_dictionary.md` assumptions, Member 2's `reports/model_metrics.json` metrics & statistical caveats, and integration health checks.

---

## 4. Documented Assumptions & Rigor (For Faculty Panel)

1. **Dataset Scope:** 129 deidentified MIMIC patient records aligned into a 30-day window (`3,097` hourly intervals).
2. **Capacity Lens:** Under Member 1's 135-bed hospital-wide proxy, 45 peak active patients equal `33.33%` occupancy (`0` gridlock-positive rows). Both Member 2's models and Member 3's dashboard default to the agreed **45-bed ER-wing stress-test configuration** (`gridlock_threshold_pct = 90%`) so >90% overcrowding episodes and overflow interventions can be modeled realistically. Switchable back to `135 beds` anytime in the sidebar.
3. **Metric Clarity:** `avg_ed_duration_min` represents ER registration-to-exit duration, not verified triage wait time.
4. **Temporal Validation Caveat:** As documented by Member 2, positive gridlock hours belong to one continuous surge episode; temporal cross-validation on multi-episode hospital logs is required before operational deployment.

---

## 5. How to Run & 3-Minute Live Demo Playbook (Tuesday, Dec 22)

### Launch Command
```powershell
cd C:\Users\Admin\.gemini\antigravity\scratch\ER-Intelligence\member3_dashboard
python -m streamlit run app.py
```

### 3-Minute Demo Flow
1. **Open on `Dashboard` (starts on Stage 4 — Pre-Breach Trauma Surge):**
   - Point out the header (**Member 1 Data • Member 2 ML Active**) and the separation between **Current ER Occupancy (`86.7%`)** and **4-Hr ML Gridlock Risk (`85%`)**.
   - Show the **3D Isometric ER Ward**, **ER Occupancy Trend** (crossing `93%` two hours ahead), **SVG Bed Grid**, and real **Patient Activity** records (`PT-{subject_id}`).
   - Slide **What-If Intervention (`+10 Beds`)** and click **`✓ Apply Changes`** to show risk drop sharply right on screen!
2. **Switch to `Simulation` and click `↺ Reset` → `Next Step →` through Stages 1 to 6:**
   - Narrate the full clinical progression from green `Steady / Elective` (Stage 1) → orange `Trauma Surge` (Stage 3) → `ML 4-Hour Forecast` (Stage 4) → red `Code Blue` (Stage 5) → `Recovery Intervention` (Stage 6).
3. **Show `Bottleneck Analysis` (Module 4):**
   - Highlight the **Peak-Hour Heatmap**, **Member 2 Feature Importance**, and **Top Patient Diagnoses & LOS**.
4. **Close on `About`:**
   - Show Member 2's real metrics alongside the transparent **Simulation Assumptions & Validation Warnings** to highlight strong data-science rigor.
