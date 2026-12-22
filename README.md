# 🏠 House Price Prediction System Using Machine Learning

A complete, interactive Machine Learning web application built with **Streamlit** that predicts house selling prices based on property characteristics.

---

## 📋 Project Overview

| Attribute       | Details |
|-----------------|---------|
| **Project Type** | Academic ML College Project |
| **Problem Type** | Supervised Regression |
| **Dataset**     | House Price Prediction Dataset (2,000 records) |
| **Target**      | Selling Price of a House |
| **Algorithms**  | Linear Regression, Decision Tree, Random Forest, Gradient Boosting |
| **Frontend**    | Streamlit Web Dashboard |

---

## 🗂️ Project Structure

```
House_Price_Prediction/
│
├── app.py                              ← Main Streamlit application
├── train_model.py                      ← Offline model training script
├── House Price Prediction Dataset.csv  ← Original Kaggle dataset
├── requirements.txt                    ← Python dependencies
├── README.md                           ← This file
│
└── models/
    └── best_model.joblib               ← Saved best ML model (generated after training)
```

---

## 🚀 Getting Started

### Step 1 — Install Python
Download and install Python 3.10+ from [python.org](https://www.python.org).

### Step 2 — Open Project Folder
```bash
cd House_Price_Prediction
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — (Optional) Pre-train and Save the Model
Running this script trains all four models once and saves the best one to `models/best_model.joblib`.
The Streamlit app also trains on first launch, but this avoids repeated training.
```bash
python train_model.py
```

### Step 5 — Run the Streamlit Application
```bash
streamlit run app.py
```

### Step 6 — Open in Browser
Streamlit will display a local URL (e.g., `http://localhost:8501`). Open it in your browser.

---

## 📊 Dashboard Sections

| Section | Description |
|---------|-------------|
| 🏡 Home | Project overview, dataset summary |
| 📋 Dataset Explorer | Preview, stats, download |
| 📊 Data Visualizations | 9 interactive charts |
| 🤖 Model Training & Comparison | Metrics, comparison table, Actual vs Predicted |
| 🔮 Predict Price | Interactive prediction form |
| ℹ️ About Project | Methodology, viva Q&A |

---

## 🤖 Machine Learning Models

| Model | Description |
|-------|-------------|
| Linear Regression | Baseline parametric model |
| Decision Tree Regressor | Non-parametric tree-based model |
| Random Forest Regressor | Ensemble of 200 decision trees (bagging) |
| Gradient Boosting Regressor | Sequential ensemble (boosting) |

**Best model** is auto-selected based on the highest **R² score** on the test set.

---

## 📦 Dependencies

```
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.19.0
joblib>=1.3.0
```

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Dataset not found | Ensure `House Price Prediction Dataset.csv` is in the same folder as `app.py` |
| Model not found | Run `python train_model.py` or let the app train on first launch |
| Port already in use | Run `streamlit run app.py --server.port 8502` |

---

## 🗃️ GitHub Submission

```bash
git init
git add .
git commit -m "Initial commit: House Price Prediction System"
git branch -M main
git remote add origin https://github.com/<your-username>/House-Price-Prediction.git
git push -u origin main
```

> **Note:** Do not commit `models/best_model.joblib` if the file is large — add it to `.gitignore` or use Git LFS.

---

## 📄 License
This project is for academic purposes only.
