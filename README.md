# Uber Fare Prediction — End-to-End Machine Learning Project

An end-to-end machine learning project predicting Uber trip fares in New York City, combining **Exploratory Data Analysis (EDA)**, **Preprocessing & Regression Modeling**, and **Flask Web Deployment** into one unified repository.

> **Note:** This repository unifies the three individual project tasks with preserved Git commit history:
> - Task 1 ([`uber-fare-prediction-eda`](https://github.com/mo7amed3ali/uber-fare-prediction-eda)) → `01_eda/`
> - Task 2 ([`uber-fare-prediction-modeling`](https://github.com/mo7amed3ali/uber-fare-prediction-modeling)) → `02_modeling/`
> - Task 3 ([`uber-fare-prediction-deployment`](https://github.com/mo7amed3ali/uber-fare-prediction-deployment)) → `03_deployment/`

---

## Repository Structure

```text
uber-fare-prediction/
│
├── 01_eda/
│   ├── Uber_Fare_Prediction_EDA.ipynb
│   ├── Uber_Fare_Prediction_Task_1_EDA.pdf
│   └── README.md
│
├── 02_modeling/
│   ├── task2.ipynb
│   ├── Uber Fare Prediction ML.pptx
│   └── README.md
│
├── 03_deployment/
│   ├── app.py
│   ├── requirements.txt
│   ├── task_3_test.ipynb
│   ├── templates/
│   │   └── index.html
│   └── README.md
│
├── .gitignore
└── README.md
```

---

## Project Stages

### 1. Exploratory Data Analysis (`01_eda/`)
- Explored **500,000 ride records** (cleaned to **487,742 valid records** after handling missing values, invalid fares, coordinates, passenger counts, and distance anomalies).
- Key finding: trip distance had the strongest positive linear correlation with fare amount (~**0.838**), with peak average fares around 5 AM and peak demand around 7 PM.

### 2. Data Preprocessing & Regression Modeling (`02_modeling/`)
- Built preprocessing and regression pipelines over **487,742 rows × 26 columns** targeting `fare_amount`.
- Compared a baseline **Linear Regression** model against a **Tuned Random Forest Regressor** (`RandomizedSearchCV` with 5-fold cross-validation):

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 2.4143 | 4.8874 | 0.7368 |
| **Tuned Random Forest** | **1.6465** | **3.4732** | **0.8671** |

### 3. Model Deployment (`03_deployment/`)
- Built a **Flask** web interface (`app.py` + `templates/index.html`) serving the serialized Scikit-learn pipeline (`uber_fare_model.joblib`, ~197 MB, automatically downloaded on first run from the [`uber-fare-prediction-deployment`](https://github.com/mo7amed3ali/uber-fare-prediction-deployment) repository).
- Accepts 20 trip, weather, traffic, temporal, and geospatial/airport-distance features and returns real-time fare predictions.

---

## Running the Web App Locally

```bash
git clone https://github.com/mo7amed3ali/uber-fare-prediction.git
cd uber-fare-prediction/03_deployment
pip install -r requirements.txt
python app.py
```

> **Note:** On the first startup, `app.py` automatically downloads `uber_fare_model.joblib` (~197 MB) from [`uber-fare-prediction-deployment`](https://github.com/mo7amed3ali/uber-fare-prediction-deployment) into `03_deployment/` if it is not already present.

Then open:

```text
http://127.0.0.1:5000
```

---

## Author

**Mohamed Ali**
- GitHub: [mo7amed3ali](https://github.com/mo7amed3ali)
