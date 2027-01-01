# Student Performance Evaluation & Prediction System

A beginner-friendly end-to-end Data Science project for college evaluation and a professional portfolio. It explores student academic indicators and uses a Random Forest Regression model to estimate final scores.

## Features
- Interactive Streamlit dashboard with academic KPIs
- Score distribution and performance-category visualisations
- Filterable student dataset with CSV download
- Machine-learning score prediction
- Model evaluation using MAE, RMSE and R²

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit.

## Project structure
```text
Student_Performance_Evaluation/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── student_performance.csv
└── report.pdf
```

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install packages:
   `pip install -r requirements.txt`
4. Start the app:
   `streamlit run app.py`

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, `README.md`, and the `data` folder to a GitHub repository.
2. In Streamlit Community Cloud, create a new app and select that repository.
3. Set the main file path to `app.py` and deploy.

## Dataset
The included 500-row dataset is synthetic and generated for this demonstration. It is not real student information. Replace it with institution-approved, anonymised data if permitted.

## Methodology
- Features: study hours, attendance, assignment score, previous score, sleep hours.
- Target: final score.
- Split: 80% training and 20% testing (`random_state=42`).
- Model: RandomForestRegressor (150 trees).
- Metrics: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared (R²).

## Responsible use
Predictions are estimates for learning and demonstration only. They must not be used as the sole basis for grading, admissions, scholarships, or other high-impact decisions.
