# House Price Prediction

Machine learning web application for predicting residential property prices using a CatBoost regression model (`CatBoostRegressor`), developed as part of applied AI work at the Artificial Intelligence Laboratory, Telkom University.

Given property attributes (`Area`, `Room`, `Parking`, `Warehouse`, `Elevator`, and `Address`), the model estimates housing prices in Iranian Rial and USD.

## Repository Structure

This repository contains two runnable implementations of the same model pipeline:

```text
.
|-- HousePricing/            # Standalone Streamlit app loading a pre-trained CatBoost joblib model
|   |-- Pricing.csv
|   |-- Pricing.ipynb
|   |-- catboost_moodel.joblib
|   |-- app.py
|   `-- requirements.txt
|-- HousePricingAPI/         # Decoupled FastAPI prediction service + Streamlit frontend client
|   |-- Pricing.csv
|   |-- Pricing.ipynb
|   |-- api.py               # Trains CatBoostRegressor with IQR outlier filtering and exposes POST /predict
|   `-- app.py               # Streamlit UI calling http://127.0.0.1:8000/predict
`-- requirements.txt
```

## Tech Stack

- **Modeling**: Python, CatBoost, scikit-learn, pandas, NumPy, joblib
- **Interface & API**: Streamlit, FastAPI, Uvicorn

## Run Locally

```bash
python -m venv .venv
# Activate your virtual environment, then install dependencies:
pip install -r requirements.txt
```

### Option 1: Standalone Streamlit App

```bash
streamlit run HousePricing/app.py
```

### Option 2: FastAPI Backend + Streamlit Client

Install API dependencies (`pip install fastapi uvicorn requests scikit-learn matplotlib seaborn`), then start both processes:

```bash
uvicorn HousePricingAPI.api:app --host 127.0.0.1 --port 8000
streamlit run HousePricingAPI/app.py
```
