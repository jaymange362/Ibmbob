# ============================================================
# House Price Prediction System — Offline Model Training Script
# Run this script once to train all models and save the best one.
# Usage: python train_model.py
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ─────────────────────────────────────────────
# Paths and constants
# ─────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR     = os.path.join(BASE_DIR, "models")
MODEL_PATH    = os.path.join(MODEL_DIR, "best_model.joblib")

_DATASET_NAME   = "House Price Prediction Dataset.csv"
_CANDIDATES     = [
    os.path.join(BASE_DIR, _DATASET_NAME),
    os.path.join(os.path.expanduser("~"), "Downloads", "archive", _DATASET_NAME),
    os.path.join(os.path.expanduser("~"), "Downloads", _DATASET_NAME),
    os.path.join(os.path.expanduser("~"), "Desktop",   _DATASET_NAME),
]
DATASET_PATH  = next((p for p in _CANDIDATES if os.path.exists(p)), os.path.join(BASE_DIR, _DATASET_NAME))

NUMERICAL_FEATURES   = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]
CATEGORICAL_FEATURES = ["Location", "Condition", "Garage"]
TARGET               = "Price"


def load_dataset():
    print(f"[INFO] Loading dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Missing values: {df.isnull().sum().sum()}")
    print(f"[INFO] Duplicate rows: {df.duplicated().sum()}")
    return df


def build_preprocessor():
    """Build the ColumnTransformer."""
    numerical_transformer  = Pipeline([("scaler", StandardScaler())])
    categorical_transformer = Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([
        ("num", numerical_transformer,  NUMERICAL_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])


def train_models(df):
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"[INFO] Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    preprocessor = build_preprocessor()

    models = {
        "Linear Regression":   LinearRegression(),
        "Decision Tree":       DecisionTreeRegressor(random_state=42),
        "Random Forest":       RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingRegressor(n_estimators=200, random_state=42),
    }

    results   = {}
    pipelines = {}

    print("\n[INFO] Training models…")
    for name, model in models.items():
        print(f"  → {name}…", end=" ", flush=True)
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred)
        mse  = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_test, y_pred)

        results[name]   = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
        pipelines[name] = pipe
        print(f"R²={r2:.4f}  RMSE={rmse:,.0f}")

    # Select best model
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_pipe = pipelines[best_name]

    return results, best_name, best_pipe


def print_results(results, best_name):
    print("\n" + "="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)
    for name, m in results.items():
        marker = " ← BEST" if name == best_name else ""
        print(f"\n  {name}{marker}")
        print(f"    MAE  : {m['MAE']:,.2f}")
        print(f"    MSE  : {m['MSE']:,.2f}")
        print(f"    RMSE : {m['RMSE']:,.2f}")
        print(f"    R²   : {m['R2']:.4f}")
    print("\n" + "="*60)
    print(f"✅ Best Model: {best_name}  (R² = {results[best_name]['R2']:.4f})")
    print("="*60)


def save_model(pipeline, model_name):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "model_name": model_name}, MODEL_PATH)
    print(f"\n[INFO] Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    df             = load_dataset()
    results, best_name, best_pipe = train_models(df)
    print_results(results, best_name)
    save_model(best_pipe, best_name)
    print("[INFO] Done. Run 'streamlit run app.py' to start the dashboard.")
