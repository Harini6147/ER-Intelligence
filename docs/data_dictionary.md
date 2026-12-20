# Data Dictionary

## Hospital Code Blue & ER Bed-Gridlock Prediction System

### 1. Patient Cleaned Dataset

**File:** `data/processed/patient_cleaned.csv`

- `subject_id` – Unique patient identifier.
- `hadm_id` – Hospital admission identifier.
- `admittime` – Original admission date and time.
- `dischtime` – Original discharge date and time.
- `admission_type` – Type of hospital admission.
- `diagnosis` – Patient diagnosis.
- `los_hours` – Length of stay in hours.
- `aligned_admittime` – Synthetic aligned admission time.
- `aligned_dischtime` – Synthetic aligned discharge time.
- `aligned_los_hours` – Length of stay after alignment.
- `ed_duration_min` – ER registration-to-exit duration in minutes.

### 2. Hourly Processed Dataset

**File:** `data/processed/hourly_processed.csv`

- `timestamp` – Hourly timestamp.
- `hour_of_day` – Hour of the day.
- `day_of_week` – Day of the week.
- `admissions_count` – Number of admissions per hour.
- `emergency_count` – Number of emergency admissions.
- `emergency_pct` – Percentage of emergency admissions.
- `active_patients` – Number of active admitted patients.
- `avg_ed_duration_min` – Average ER registration-to-exit duration.
- `occupancy_pct` – Estimated inpatient bed occupancy percentage.
- `arrival_cluster` – K-Means cluster label; -1 indicates no admissions.
- `occupancy_next_4h_max` – Maximum occupancy in the next four hours.
- `gridlock_next_4h` – Target: 1 if occupancy exceeds 90%, otherwise 0.

### 3. Model Files

- `kmeans_model.pkl` – Trained K-Means clustering model stored in the `models` folder.
- `kmeans_scaler.pkl` – StandardScaler used for clustering, stored in the `models` folder.

### 4. Important Assumptions and Limitations

1. The dataset contains 129 patient records.
2. Original dates are deidentified and shifted.
3. Admission dates are mapped into a synthetic 30-day window.
4. Hospital capacity is assumed to be 135 beds.
5. Occupancy represents an inpatient census proxy, not verified ER occupancy.
6. ER duration represents registration-to-exit time, not waiting time for treatment.
7. No gridlock-positive records were generated because maximum estimated occupancy was 33.33%, below the 90% threshold.
8. K-Means cluster labels are exploratory and require clinical validation.
