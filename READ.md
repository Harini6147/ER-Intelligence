# Hospital Code Blue & ER Bed-Gridlock Prediction System

## 1. Project Overview

The **Hospital Code Blue & ER Bed-Gridlock Prediction System** is a Machine Learning-based project designed to predict emergency room overcrowding, estimate patient Length of Stay (LOS), identify patient arrival patterns, and analyze hospital bottlenecks.

The system uses historical hospital patient admission data to analyze patient flow and estimate emergency room occupancy. It predicts whether ER occupancy will exceed **90% within the next 4 hours**, helping identify potential overcrowding situations in advance.

The project integrates K-Means Clustering, Regression, and Classification algorithms with data visualization to provide meaningful insights into hospital operations.

## 2. Project Objectives

- Predict whether emergency room occupancy will exceed 90% within the next 4 hours.
- Estimate patient Length of Stay (LOS) in hours.
- Identify different patient arrival patterns using K-Means Clustering.
- Analyze peak admission hours and emergency patient arrivals.
- Identify factors contributing to emergency room overcrowding.
- Visualize hospital occupancy, waiting time, and patient flow.
- Provide an interactive dashboard for monitoring predictions and analyzing hospital conditions.
- Support better hospital resource planning and bed management.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning algorithms |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Streamlit | Interactive web dashboard |
| Joblib | Saving and loading trained ML models |
| Git & GitHub | Version control and project management |

### Machine Learning Algorithms

**1. K-Means Clustering**
- Groups patient arrival patterns into three clusters.
- Identifies Trauma Surge, Seasonal Wave, and Steady Arrivals.

**2. Regression**
- Linear Regression.
- Random Forest Regressor.
- Predicts patient Length of Stay (LOS).

**3. Classification**
- Logistic Regression.
- Random Forest Classifier.
- Gradient Boosting Classifier.
- Predicts whether emergency room occupancy will exceed 90% within the next 4 hours.

## 4. Project Folder Structure

```text
hospital-er-gridlock/
│
├── data/
│   ├── raw_admissions.csv
│   └── hourly_er_data.csv
│
├── models/
│   ├── kmeans_model.pkl
│   ├── los_model.pkl
│   └── gridlock_model.pkl
│
├── src/
│   ├── preprocessing_kmeans.py
│   ├── train_models.py
│   └── bottleneck_eda.py
│
├── reports/
│   └── model_metrics.json
│
├── docs/
│   ├── data_dictionary.md
│   ├── model_card.md
│   └── final_presentation.pptx
│
├── app.py
├── requirements.txt
└── README.md
```

## 5. Implementation Steps

### Step 1: Data Collection
- Collect hospital patient admission data from the Kaggle dataset.
- Store the original dataset in `data/raw_admissions.csv`.

### Step 2: Data Preprocessing
- Handle missing values and duplicate records.
- Convert admission and discharge dates into datetime format.
- Calculate patient Length of Stay in hours.
- Aggregate patient admission records into hourly intervals.
- Calculate occupancy percentage, average waiting time, and active patients.
- Generate the `gridlock_next_4h` target column.

### Step 3: K-Means Clustering
- Apply K-Means Clustering with K = 3.
- Group patient arrival patterns into three categories:
  - Trauma Surge
  - Seasonal Wave
  - Steady Arrivals
- Save the trained clustering model.

### Step 4: Patient Length of Stay Prediction
- Train Linear Regression and Random Forest Regression models.
- Predict patient Length of Stay in hours.
- Evaluate model performance using RMSE and R² score.
- Save the best-performing regression model.

### Step 5: ER Gridlock Prediction
- Train Logistic Regression, Random Forest Classifier, and Gradient Boosting Classifier.
- Predict whether ER occupancy will exceed 90% within the next 4 hours.
- Evaluate performance using Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
- Save the best-performing classification model.

### Step 6: Bottleneck Analysis
- Analyze peak-hour hospital occupancy.
- Visualize patient arrival clusters and waiting times.
- Identify major factors contributing to overcrowding.
- Generate charts using Matplotlib, Seaborn, and Plotly.

### Step 7: Interactive Dashboard Development
- Develop an interactive dashboard using Streamlit.
- Display important hospital performance indicators.
- Integrate trained Machine Learning models.
- Include a What-If simulation for ambulance surges, admission rates, and bed capacity.
- Display an alert when predicted occupancy risk crosses the 90% threshold.

## 6. Dashboard Features

The Streamlit dashboard provides the following features:

1. **Current ER Occupancy:** Displays estimated emergency room bed occupancy.
2. **4-Hour Gridlock Risk:** Shows the predicted risk of overcrowding.
3. **Average Waiting Time:** Displays estimated patient waiting time.
4. **Predicted Length of Stay:** Estimates patient hospitalization duration.
5. **Active Arrival Cluster:** Identifies the current patient arrival pattern.
6. **Occupancy Alert:** Displays an alert when the predicted occupancy exceeds the 90% threshold.
7. **What-If Simulation:** Allows users to simulate changes in ambulance arrivals, admission rates, and available bed capacity.
8. **Bottleneck Visualizations:** Displays peak-hour occupancy, arrival patterns, waiting times, and important overcrowding factors.

## 7. Expected Outcomes

- Early identification of potential emergency room overcrowding.
- Prediction of patient Length of Stay.
- Identification of different patient arrival patterns.
- Better understanding of hospital bottlenecks.
- Visual representation of hospital admission trends and occupancy.
- An interactive dashboard for exploring hospital operational data.
- Improved insights to support hospital bed management and resource planning.

## 8. Limitations

- The predictions depend on the quality and availability of historical hospital admission data.
- The dataset may not contain exact hourly emergency arrival timestamps or actual waiting times.
- Some occupancy and waiting-time values may be derived using assumptions and estimation techniques.
- The total emergency room bed capacity may be assumed for simulation purposes.
- The system is a prototype and is not connected to a live hospital management system.
- The predictions should not be treated as actual medical decisions or real-time hospital alerts.

**Dataset Disclaimer:** The Kaggle hospital patient dataset is simulated inpatient EHR data. Any derived hourly occupancy, waiting-time estimates, or gridlock alerts must be clearly identified as simulated or assumption-based results, not live hospital operational predictions.

## 9. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/hospital-er-gridlock.git
cd hospital-er-gridlock
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

Windows PowerShell:

```bash
.venv\Scripts\Activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run Data Preprocessing

```bash
python src/preprocessing_kmeans.py
```

### Step 6: Train Machine Learning Models

```bash
python src/train_models.py
```

### Step 7: Run the Dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the dashboard.

---

## 10. Conclusion

The Hospital Code Blue & ER Bed-Gridlock Prediction System demonstrates how Machine Learning can be applied to hospital operational data to predict emergency room overcrowding, estimate patient Length of Stay, and identify patient arrival patterns.

By combining data preprocessing, clustering, regression, classification, bottleneck analysis, and an interactive Streamlit dashboard, the project provides a unified platform for understanding hospital patient flow and exploring potential overcrowding scenarios.