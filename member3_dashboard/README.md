# Member 3 — Analytics, Visualization & UI Dashboard (`member3_dashboard/`)

> **Role:** Analytics, Visualization & UI Lead  
> **Scope:** Module 4 (Bottleneck Analysis) + High-Tech Interactive Command Cockpit + 6-Stage Step-by-Step ER Gridlock Simulation  
> **Repository Isolation:** All Member 3 files live exclusively inside `member3_dashboard/`. **Zero files created by Member 1 (`data/`, `docs/`, `models/`, `src/preprocessing_kmeans.py`, `READ.md`, `requirements.txt`) were modified.**

---

## 1. Folder Structure

```text
ER-Intelligence/
├── data/                                   # Member 1 (UNTOUCHED, read-only)
│   └── processed/
│       ├── hourly_processed.csv            # 3,097 hourly intervals + K-Means clusters
│       └── patient_cleaned.csv             # 129 real cleaned patient admission records
├── docs/                                   # Member 1 (UNTOUCHED)
├── models/                                 # Member 1 K-Means + upcoming Member 2 .pkl models
├── src/                                    # Member 1 preprocessing (UNTOUCHED)
└── member3_dashboard/                      # <-- All Member 3 deliverables live here
    ├── README.md                           # This documentation
    ├── requirements.txt                    # Dashboard & visualization dependencies
    ├── .streamlit/
    │   └── config.toml                     # Dark midnight clinical theme
    ├── app.py                              # Unified ER Intelligence Command Cockpit (7 pages)
    ├── src/
    │   ├── __init__.py
    │   ├── schema.py                       # Read-only Member 1 loader + auto-detect Member 2 models
    │   ├── fallback_models.py              # Temporary baseline models trained on Member 1 real CSVs
    │   ├── bottleneck_eda.py               # Module 4 Bottleneck Analytics + slide HTML chart export
    │   ├── simulation.py                   # 6-stage Next Step simulation engine (real census + patients)
    │   └── visualization.py                # 3D Isometric ER Ward SVG, SVG Bed Grid, Risk Ring, Charts
    ├── fallback_models/                    # Local fallback .pkl models (never touches root models/)
    └── outputs/
        └── charts/                         # Exported interactive HTML bottleneck charts for slides
```

---

## 2. How Member 3 Connects to Member 1 & Member 2

### Member 1 Integration (Live Right Now — Read-Only)
- Reads `../data/processed/hourly_processed.csv` (`3,097` hourly intervals, `hour_of_day`, `day_of_week`, `admissions_count`, `emergency_pct`, `active_patients`, `avg_ed_duration_min`, `occupancy_pct`, `arrival_cluster`).
- Reads `../data/processed/patient_cleaned.csv` (`129` real cleaned patient records) to populate **real pseudonymous Patient Activity cards** (`PT-{subject_id}`, real `admission_type`, real `diagnosis`, real `ed_duration_min` / `los_hours`) active at each simulation timestamp.
- Maps Member 1's actual K-Means cluster centroids directly:
  - `arrival_cluster = -1` → **Quiet / No New Arrivals** (2,982 hrs)
  - `arrival_cluster = 0` → **Seasonal / Emergency Wave** (96 hrs, 100% emergency, ~1/hr)
  - `arrival_cluster = 1` → **Trauma Surge** (12 hrs, 91.7% emergency, 2–3/hr burst, longest ER duration ~407 min)
  - `arrival_cluster = 2` → **Steady / Elective Arrivals** (7 hrs, 0% emergency)

### Member 2 Auto-Detection (Zero-Conflict Swap-In)
- On launch, `src/schema.py` automatically checks the shared repo root for:
  - `../models/los_model.pkl`
  - `../models/gridlock_model.pkl`
  - `../reports/model_metrics.json` (optional)
- **Before Member 2 pushes:** `member3_dashboard` trains local baseline models on Member 1's **real CSVs** and saves them strictly inside `member3_dashboard/fallback_models/` so the dashboard works end-to-end immediately without touching the root `models/` folder.
- **Once Member 2 pushes:** Simply click **Reload Member 1 & 2 Files** in the sidebar (or restart Streamlit). `schema.py` automatically detects Member 2's `.pkl` models, inspects `model.feature_names_in_` to align feature column order automatically (supporting aliases like `hour` / `hour_of_day`, `occupancy_pct` / `er_occupancy_pct`, `arrival_cluster` / `cluster_id`), and switches the header indicator to **Member 1 Data • Member 2 ML Active**.

---

## 3. Summary of Changes & Features Built

1. **Unified High-Tech Bento Command Cockpit (`Dashboard`)**
   - Midnight-navy glassmorphism UI with glowing ECG header bar, green `● System Online` badge, and 4 neon progress-bar KPI cards (**ER Occupancy**, **Gridlock Risk (4-Hr ML)**, **Avg ER Duration**, **Predicted LOS**).
   - Explicitly separates **Current ER Occupancy (%)** from **4-Hour ML Gridlock Probability (%)** everywhere in the UI.
   - Interactive **Simulation Scenario** panel with a **live data-driven 3D Isometric ER Ward SVG** (16 extruded isometric bays that change color dynamically from real bed statuses + dynamic ambulance-bay surge glow), circular **4-Hour Gridlock Risk Donut Ring**, and `← Previous` / `Next Step →` / `↺ Reset` controls.
   - **ER Occupancy Trend** chart (cyan solid Actual + purple dashed 4-hour Prediction + red peak badge) and **Bed Availability** grid using miniature glowing **hospital bed SVG icons**.
   - Bottom 3-card row: **Patient Activity** (real `patient_cleaned.csv` records), **Key Insights**, and interactive **What-If Intervention** (`+5` to `+25` overflow beds slider with live `Current Risk → After Intervention` preview and `✓ Apply Changes`).

2. **6-Stage Step-by-Step Simulation (`Simulation`)**
   - **Stage 1 (Stable):** Baseline active census, real patient cards, green ER bed grid.
   - **Stage 2 (Rising Volume):** Climbing active census, growing queue, arrival trend chart.
   - **Stage 3 (Trauma Surge):** Member 1's K-Means Cluster 1 highlighted in orange + high-acuity intake.
   - **Stage 4 (ML 4-Hour Forecast):** Classifier probability gauge + 4-hour lookahead occupancy chart + model reasoning.
   - **Stage 5 (Code Blue):** Peak saturation (45 active patients breaching 90% under ER-wing capacity) + critical red bed grid.
   - **Stage 6 (What-If Intervention):** Add overflow ER beds (`OV-01`..`OV-10`) & expedite discharge duration; re-runs ML models live to display a **Before vs. After** comparison.

3. **Dedicated Module 4 Bottleneck Analytics (`Bottleneck Analysis` & `Analytics`)**
   - Peak-Hour × Day-of-Week ER Occupancy Heatmap
   - Model Feature Importance (4-Hr Gridlock & LOS drivers)
   - K-Means Arrival Cluster vs. ER Duration box plot & Admission Intensity bar chart
   - Bottleneck Pressure Map (Active Patients vs. ER Duration)
   - Top Patient Diagnoses & Median LOS from `patient_cleaned.csv`
   - Standalone CLI script (`python -m src.bottleneck_eda`) exporting 8 interactive HTML charts to `member3_dashboard/outputs/charts/` for presentation slides.

4. **Additional Pages**
   - **Patient Activity:** Synchronized stage switcher, Live Patient Flow Pipeline, full real patient cards, and searchable 129-row cleaned patient table.
   - **What-If Scenario:** Full custom feature slider lab calling live `los_model.pkl` & `gridlock_model.pkl`.
   - **About:** Documented simulation assumptions (aligned with Member 1's `docs/data_dictionary.md`), live Member 1 & 2 artifact health check, and model evaluation metrics.

---

## 4. Important Capacity & Data Assumptions (Transparent for Evaluation)

Aligned directly with Member 1's `../docs/data_dictionary.md`:
1. The dataset consists of **129 deidentified MIMIC patient records** aligned into a synthetic 30-day window (`3,097` hourly intervals).
2. Under Member 1's hospital-wide assumption of **135 inpatient beds**, maximum concurrent census (`45` active patients) reaches **`33.33%`** occupancy (`0` gridlock-positive rows).
3. To enable meaningful >90% **Code Blue** overcrowding and recovery simulation on the real census curve, the dashboard defaults to a **45-bed ER-wing stress-test lens** (where 41 real peak hours cross >90%). Evaluators can switch back to the **135-bed Hospital-Wide Proxy** anytime under **Sidebar → Capacity & Data Settings**.
4. `avg_ed_duration_min` represents **ER registration-to-exit duration**, not verified triage wait time, and is clearly labeled as such throughout the dashboard.

---

## 5. How to Run Member 3's Dashboard

From the repository root (`ER-Intelligence/`):

```powershell
cd member3_dashboard

# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. (Optional) Export all 8 interactive Module 4 bottleneck charts to outputs/charts/
python -m src.bottleneck_eda

# 3. Launch the interactive command-center dashboard
python -m streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).
