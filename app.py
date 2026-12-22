# ============================================================
# House Price Prediction System Using Machine Learning
# Main Streamlit Application
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
_BASE_DIR    = os.path.dirname(os.path.abspath(__file__))

# Look for dataset in the project folder first; fall back to common download locations
_DATASET_NAME = "House Price Prediction Dataset.csv"
_CANDIDATE_PATHS = [
    os.path.join(_BASE_DIR, _DATASET_NAME),
    os.path.join(os.path.expanduser("~"), "Downloads", "archive", _DATASET_NAME),
    os.path.join(os.path.expanduser("~"), "Downloads", _DATASET_NAME),
    os.path.join(os.path.expanduser("~"), "Desktop",   _DATASET_NAME),
]
DATASET_PATH = next((p for p in _CANDIDATE_PATHS if os.path.exists(p)), os.path.join(_BASE_DIR, _DATASET_NAME))
MODEL_PATH   = os.path.join(_BASE_DIR, "models", "best_model.joblib")

NUMERICAL_FEATURES    = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]
CATEGORICAL_FEATURES  = ["Location", "Condition", "Garage"]
TARGET                = "Price"

LOCATION_OPTIONS  = ["Downtown", "Suburban", "Urban", "Rural"]
CONDITION_OPTIONS = ["Excellent", "Good", "Fair", "Poor"]
GARAGE_OPTIONS    = ["Yes", "No"]


# ─────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {background: #1a1f36;}
    [data-testid="stSidebar"] * {color: #e0e6f0 !important;}

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #f7f9fc;
        border: 1px solid #dde3ec;
        border-radius: 10px;
        padding: 16px 20px;
    }
    div[data-testid="stMetric"] label {color: #5a6a85 !important; font-size: 13px;}
    div[data-testid="stMetric"] div   {color: #1a1f36 !important; font-size: 22px; font-weight: 700;}

    /* Section headings */
    .section-title {
        color: #1a1f36;
        font-size: 1.6rem;
        font-weight: 700;
        border-left: 5px solid #3b82d4;
        padding-left: 12px;
        margin-bottom: 1rem;
    }
    .sub-title {color: #3b5bdb; font-size: 1.1rem; font-weight: 600;}

    /* Prediction result box */
    .pred-box {
        background: linear-gradient(135deg, #1a1f36 0%, #3b5bdb 100%);
        color: #fff !important;
        border-radius: 14px;
        padding: 28px 36px;
        text-align: center;
        margin-top: 20px;
    }
    .pred-box .pred-label {font-size: 1rem; opacity: .8; letter-spacing: .05em;}
    .pred-box .pred-value {font-size: 2.4rem; font-weight: 800; margin-top: 6px;}
    .pred-box .pred-note  {font-size: .85rem; opacity: .7; margin-top: 8px;}

    /* Info banner */
    .info-banner {
        background:#eef3ff; border-left:4px solid #3b5bdb;
        border-radius:6px; padding:12px 16px; margin-bottom:12px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    """Load and validate the dataset."""
    df = pd.read_csv(DATASET_PATH)

    # Validate expected columns
    required = ["Id", "Area", "Bedrooms", "Bathrooms", "Floors",
                "YearBuilt", "Location", "Condition", "Garage", "Price"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing columns: {missing_cols}")

    return df


# ─────────────────────────────────────────────
# Preprocessing pipeline builder
# ─────────────────────────────────────────────
def build_preprocessor():
    """Build the ColumnTransformer preprocessing pipeline."""
    numerical_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, NUMERICAL_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    return preprocessor


# ─────────────────────────────────────────────
# Model training
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_and_select_model(_df):
    """
    Train four regression models, evaluate them, and return
    results + the best pipeline (preprocessor + model).
    Uses _df prefix so Streamlit does not hash the DataFrame.
    """
    df = _df.copy()
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    preprocessor = build_preprocessor()

    models = {
        "Linear Regression":        LinearRegression(),
        "Decision Tree":            DecisionTreeRegressor(random_state=42),
        "Random Forest":            RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":        GradientBoostingRegressor(n_estimators=200, random_state=42),
    }

    results   = {}
    pipelines = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred)
        mse  = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_test, y_pred)

        results[name]   = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
        pipelines[name] = pipe

    # Select best model by highest R² score
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_pipe = pipelines[best_name]

    # Save the best model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"pipeline": best_pipe, "model_name": best_name}, MODEL_PATH)

    # Build y_test / predictions dict for charts
    y_pred_best = best_pipe.predict(X_test)

    return results, best_name, best_pipe, y_test.values, y_pred_best


# ─────────────────────────────────────────────
# Load saved model (if available)
# ─────────────────────────────────────────────
def load_saved_model():
    """Load model from disk if it exists."""
    if os.path.exists(MODEL_PATH):
        artifact = joblib.load(MODEL_PATH)
        return artifact["pipeline"], artifact["model_name"]
    return None, None


# ─────────────────────────────────────────────
# Predict a single input
# ─────────────────────────────────────────────
def predict_price(pipeline, area, bedrooms, bathrooms, floors,
                  year_built, location, condition, garage):
    """Run the saved pipeline on user inputs and return predicted price."""
    input_df = pd.DataFrame([{
        "Area":      area,
        "Bedrooms":  bedrooms,
        "Bathrooms": bathrooms,
        "Floors":    floors,
        "YearBuilt": year_built,
        "Location":  location,
        "Condition": condition,
        "Garage":    garage,
    }])
    prediction = pipeline.predict(input_df)[0]
    return max(0, prediction)   # price cannot be negative


# ─────────────────────────────────────────────
# Matplotlib helper: set clean style
# ─────────────────────────────────────────────
def apply_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "axes.edgecolor":   "#cccccc",
        "axes.grid":        True,
        "grid.color":       "#eeeeee",
        "grid.linewidth":   0.8,
        "font.family":      "sans-serif",
    })


# ═══════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ═══════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏠 House Price Prediction")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏡 Home", "📋 Dataset Explorer", "📊 Data Visualizations",
         "🤖 Model Training & Comparison", "🔮 Predict Price", "ℹ️ About Project"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("<small>Machine Learning College Project</small>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load data (shared across pages)
# ─────────────────────────────────────────────
try:
    df = load_data()
    data_ok = True
except Exception as e:
    st.error(f"❌ Could not load dataset: {e}")
    st.stop()


# ═══════════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════════
if page == "🏡 Home":
    st.markdown('<p class="section-title">🏠 House Price Prediction System</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-banner">
    Welcome to the <b>House Price Prediction System</b> — an interactive Machine Learning application
    that estimates house selling prices based on property characteristics.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📂 Total Records",  f"{len(df):,}")
    col2.metric("🗂️ Total Features", "8 Input Features")
    col3.metric("🎯 Target Variable", "Price")
    col4.metric("🤖 Algorithms",     "4 ML Models")

    st.markdown("---")

    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown('<p class="sub-title">📌 Project Objective</p>', unsafe_allow_html=True)
        st.markdown("""
        This project builds a **supervised Machine Learning regression system** to predict
        the selling price of a house based on its physical and locational attributes.

        The system:
        - Analyses and visualises housing data
        - Trains **4 regression algorithms** (Linear Regression, Decision Tree, Random Forest, Gradient Boosting)
        - Automatically selects the **best-performing model** based on R² score
        - Provides an interactive **price prediction form**
        """)

    with c2:
        st.markdown('<p class="sub-title">🧠 What is Machine Learning?</p>', unsafe_allow_html=True)
        st.markdown("""
        Machine Learning (ML) is a branch of Artificial Intelligence where **algorithms learn
        patterns from data** without being explicitly programmed with rules.

        In this project, ML algorithms learn the relationship between house features (area,
        bedrooms, location, etc.) and their selling prices from historical data.  
        Once trained, the model can **predict the price of a new house** it has never seen before.
        """)

    st.markdown("---")
    st.markdown('<p class="sub-title">📄 Dataset Overview</p>', unsafe_allow_html=True)

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Rows",    f"{df.shape[0]:,}")
    col_b.metric("Columns", f"{df.shape[1]}")
    col_c.metric("Missing Values", f"{df.isnull().sum().sum()}")
    col_d.metric("Duplicate Rows", f"{df.duplicated().sum()}")

    st.markdown("**Column Summary**")
    desc_data = {
        "Column":      ["Id", "Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt", "Location", "Condition", "Garage", "Price"],
        "Type":        ["int", "int", "int", "int", "int", "int", "str", "str", "str", "int"],
        "Role":        ["Identifier (excluded)", "Feature", "Feature", "Feature", "Feature", "Feature", "Feature (categorical)", "Feature (categorical)", "Feature (categorical)", "Target"],
        "Description": [
            "Unique house ID",
            "Area of the house",
            "Number of bedrooms",
            "Number of bathrooms",
            "Number of floors",
            "Year the house was built",
            "Location category: Downtown / Suburban / Urban / Rural",
            "House condition: Excellent / Good / Fair / Poor",
            "Garage available: Yes / No",
            "Selling price (target variable)",
        ],
    }
    st.dataframe(pd.DataFrame(desc_data), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════
# PAGE: DATASET EXPLORER
# ═══════════════════════════════════════════════
elif page == "📋 Dataset Explorer":
    st.markdown('<p class="section-title">📋 Dataset Explorer</p>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📄 Preview & Info", "🔢 Numerical Summary", "🔤 Categorical Summary"])

    with tab1:
        st.markdown("**First 5 Records**")
        st.dataframe(df.head(), use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows",    f"{df.shape[0]:,}")
        c2.metric("Total Columns", f"{df.shape[1]}")
        c3.metric("Missing Values",f"{df.isnull().sum().sum()}")
        c4.metric("Duplicate Rows",f"{df.duplicated().sum()}")

        st.markdown("**Data Types**")
        dtype_df = df.dtypes.reset_index()
        dtype_df.columns = ["Column", "Data Type"]
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.markdown("**Missing Values per Column**")
        mv = df.isnull().sum().reset_index()
        mv.columns = ["Column", "Missing Count"]
        mv["Missing %"] = (mv["Missing Count"] / len(df) * 100).round(2)
        st.dataframe(mv, use_container_width=True, hide_index=True)

        # Download button
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Dataset as CSV", csv_bytes, "house_price_data.csv", "text/csv")

    with tab2:
        num_cols = NUMERICAL_FEATURES + [TARGET]
        st.markdown("**Descriptive Statistics — Numerical Features**")
        st.dataframe(df[num_cols].describe().T.round(2), use_container_width=True)

    with tab3:
        for col in CATEGORICAL_FEATURES:
            st.markdown(f"**{col} — Value Counts**")
            vc = df[col].value_counts().reset_index()
            vc.columns = [col, "Count"]
            vc["Percentage"] = (vc["Count"] / len(df) * 100).round(2)
            st.dataframe(vc, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════
# PAGE: DATA VISUALIZATIONS
# ═══════════════════════════════════════════════
elif page == "📊 Data Visualizations":
    st.markdown('<p class="section-title">📊 Data Visualizations</p>', unsafe_allow_html=True)
    apply_plot_style()

    # 1. Price Distribution
    st.markdown("#### 1️⃣ House Price Distribution")
    fig = px.histogram(df, x="Price", nbins=50,
                       title="Distribution of House Prices",
                       color_discrete_sequence=["#3b5bdb"],
                       labels={"Price": "Selling Price"})
    fig.update_layout(bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The histogram shows how house prices are distributed across the dataset.")

    st.markdown("---")

    # 2. Area vs Price
    st.markdown("#### 2️⃣ Area vs Price Scatter Plot")
    fig2 = px.scatter(df, x="Area", y="Price", color="Location",
                      title="Area vs Selling Price (coloured by Location)",
                      opacity=0.65, hover_data=["Bedrooms", "Condition"])
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Scatter plot showing the relationship between house area and selling price, coloured by location.")

    st.markdown("---")

    # 3 & 4. Bedrooms / Bathrooms vs Price
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 3️⃣ Bedrooms vs Price")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="Bedrooms", y="Price", palette="Blues", ax=ax3)
        ax3.set_title("Bedrooms vs Price")
        ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax3.set_xlabel("Number of Bedrooms")
        ax3.set_ylabel("Selling Price")
        st.pyplot(fig3)
        plt.close(fig3)
        st.caption("Box plot showing price distribution for each bedroom count.")

    with col2:
        st.markdown("#### 4️⃣ Bathrooms vs Price")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="Bathrooms", y="Price", palette="Greens", ax=ax4)
        ax4.set_title("Bathrooms vs Price")
        ax4.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax4.set_xlabel("Number of Bathrooms")
        ax4.set_ylabel("Selling Price")
        st.pyplot(fig4)
        plt.close(fig4)
        st.caption("Box plot showing price distribution for each bathroom count.")

    st.markdown("---")

    # 5 & 6. Location / Condition
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("#### 5️⃣ Location-wise Average Price")
        avg_loc = df.groupby("Location")["Price"].mean().reset_index().sort_values("Price", ascending=False)
        fig5 = px.bar(avg_loc, x="Location", y="Price",
                      color="Location", title="Average Price by Location",
                      labels={"Price": "Average Price"})
        st.plotly_chart(fig5, use_container_width=True)

    with col4:
        st.markdown("#### 6️⃣ Condition-wise Price Comparison")
        avg_cond = df.groupby("Condition")["Price"].mean().reset_index().sort_values("Price", ascending=False)
        order = ["Excellent", "Good", "Fair", "Poor"]
        avg_cond["Condition"] = pd.Categorical(avg_cond["Condition"], categories=order, ordered=True)
        avg_cond = avg_cond.sort_values("Condition")
        fig6 = px.bar(avg_cond, x="Condition", y="Price",
                      color="Condition", title="Average Price by Condition",
                      labels={"Price": "Average Price"})
        st.plotly_chart(fig6, use_container_width=True)

    st.markdown("---")

    # 7. Correlation Heatmap
    st.markdown("#### 7️⃣ Correlation Heatmap")
    num_df = df[NUMERICAL_FEATURES + [TARGET]]
    fig7, ax7 = plt.subplots(figsize=(8, 5))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax7)
    ax7.set_title("Correlation Matrix — Numerical Features")
    st.pyplot(fig7)
    plt.close(fig7)
    st.caption("Shows pairwise linear correlations between all numerical features and the target Price.")

    st.markdown("---")

    # 8. YearBuilt vs Price
    st.markdown("#### 8️⃣ YearBuilt vs Price")
    fig8 = px.scatter(df, x="YearBuilt", y="Price", opacity=0.5,
                      color_discrete_sequence=["#f76707"],
                      title="Year Built vs Selling Price",
                      trendline="lowess")
    st.plotly_chart(fig8, use_container_width=True)
    st.caption("Scatter plot with a LOWESS trend line showing how construction year relates to price.")

    st.markdown("---")

    # 9. Garage vs Price
    st.markdown("#### 9️⃣ Garage Availability vs Price")
    fig9 = px.box(df, x="Garage", y="Price", color="Garage",
                  title="Garage Availability vs Selling Price",
                  color_discrete_map={"Yes": "#2ecc71", "No": "#e74c3c"})
    st.plotly_chart(fig9, use_container_width=True)
    st.caption("Comparison of price distributions between houses with and without a garage.")


# ═══════════════════════════════════════════════
# PAGE: MODEL TRAINING & COMPARISON
# ═══════════════════════════════════════════════
elif page == "🤖 Model Training & Comparison":
    st.markdown('<p class="section-title">🤖 Model Training & Comparison</p>', unsafe_allow_html=True)

    with st.spinner("Training all four models on the dataset… This may take a moment."):
        results, best_name, best_pipe, y_test, y_pred_best = train_and_select_model(df)

    st.success(f"✅ All models trained successfully!  🏆 **Best Model: {best_name}**")
    st.markdown("**Train / Test Split:** 80% training · 20% testing · `random_state=42`")

    # ── Metric cards ──────────────────────────
    st.markdown("### 📊 Evaluation Results")
    results_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    results_df = results_df.sort_values("R2", ascending=False).reset_index(drop=True)
    results_df["Rank"] = results_df.index + 1

    for _, row in results_df.iterrows():
        icon = "🏆" if row["Model"] == best_name else "🔹"
        with st.expander(f"{icon} {row['Model']}  — R² = {row['R2']:.4f}", expanded=(row["Model"] == best_name)):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("MAE",   f"{row['MAE']:,.0f}")
            c2.metric("MSE",   f"{row['MSE']:,.0f}")
            c3.metric("RMSE",  f"{row['RMSE']:,.0f}")
            c4.metric("R² Score", f"{row['R2']:.4f}")

    st.markdown("### 📋 Model Comparison Table")
    display_df = results_df[["Rank", "Model", "MAE", "MSE", "RMSE", "R2"]].copy()
    display_df["MAE"]  = display_df["MAE"].map("{:,.0f}".format)
    display_df["MSE"]  = display_df["MSE"].map("{:,.0f}".format)
    display_df["RMSE"] = display_df["RMSE"].map("{:,.0f}".format)
    display_df["R2"]   = display_df["R2"].map("{:.4f}".format)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Metric comparison chart ───────────────
    st.markdown("### 📈 R² Score Comparison")
    r2_df = results_df[["Model", "R2"]].sort_values("R2")
    fig_r2 = px.bar(r2_df, x="R2", y="Model", orientation="h",
                    color="R2", color_continuous_scale="Blues",
                    title="R² Score by Model (higher is better)",
                    labels={"R2": "R² Score", "Model": ""})
    st.plotly_chart(fig_r2, use_container_width=True)

    st.markdown("### 📉 RMSE Comparison")
    rmse_df = results_df[["Model", "RMSE"]].sort_values("RMSE", ascending=False)
    fig_rmse = px.bar(rmse_df, x="RMSE", y="Model", orientation="h",
                      color="RMSE", color_continuous_scale="Reds_r",
                      title="RMSE by Model (lower is better)",
                      labels={"RMSE": "RMSE", "Model": ""})
    st.plotly_chart(fig_rmse, use_container_width=True)

    st.markdown("---")

    # ── Actual vs Predicted ───────────────────
    st.markdown(f"### 🎯 Actual vs Predicted Prices — {best_name}")
    act_pred_df = pd.DataFrame({"Actual Price": y_test, "Predicted Price": y_pred_best})
    fig_ap = px.scatter(act_pred_df, x="Actual Price", y="Predicted Price",
                        opacity=0.55, title=f"Actual vs Predicted Prices ({best_name})",
                        color_discrete_sequence=["#3b5bdb"])
    # Perfect prediction line
    mn = min(y_test.min(), y_pred_best.min())
    mx = max(y_test.max(), y_pred_best.max())
    fig_ap.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx],
                                mode="lines", name="Perfect Prediction",
                                line=dict(color="#e74c3c", width=2, dash="dash")))
    st.plotly_chart(fig_ap, use_container_width=True)
    st.caption("Points on the dashed red line indicate perfect predictions. Closer points = better model accuracy.")

    st.markdown("---")
    st.markdown("### 📖 Metric Explanations")
    with st.expander("What do MAE, MSE, RMSE, and R² mean?"):
        st.markdown("""
| Metric | Full Name | Meaning |
|--------|-----------|---------|
| **MAE** | Mean Absolute Error | Average of the absolute differences between actual and predicted prices. Easy to interpret — same unit as price. |
| **MSE** | Mean Squared Error | Average of squared differences. Penalises large errors more heavily than MAE. |
| **RMSE** | Root Mean Squared Error | Square root of MSE. Same unit as price, easier to interpret than MSE. |
| **R²** | R-squared (Coefficient of Determination) | Proportion of variance in price explained by the model. Range: 0–1. Closer to 1 = better fit. **This is not a classification accuracy percentage.** |
        """)


# ═══════════════════════════════════════════════
# PAGE: PREDICT PRICE
# ═══════════════════════════════════════════════
elif page == "🔮 Predict Price":
    st.markdown('<p class="section-title">🔮 House Price Prediction</p>', unsafe_allow_html=True)

    # Try to load saved model first; fall back to training if missing
    pipeline, model_name = load_saved_model()
    if pipeline is None:
        st.info("No saved model found. Training models now — please wait…")
        with st.spinner("Training…"):
            _, best_name, pipeline, _, _ = train_and_select_model(df)
            model_name = best_name

    st.markdown(f"""
    <div class="info-banner">
    Enter the house details below and click <b>PREDICT HOUSE PRICE</b>.
    The prediction is made by the <b>{model_name}</b> model.
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):
        st.markdown("#### 🏠 House Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            area      = st.number_input("Area",        min_value=100,  max_value=10000, value=2000, step=50,
                                        help="Area of the house (original dataset units)")
            bedrooms  = st.number_input("Bedrooms",    min_value=1,    max_value=10,    value=3,    step=1)
            bathrooms = st.number_input("Bathrooms",   min_value=1,    max_value=10,    value=2,    step=1)

        with col2:
            floors     = st.number_input("Floors",     min_value=1,    max_value=5,     value=1,    step=1)
            year_built = st.number_input("Year Built", min_value=1800, max_value=2024,  value=2000, step=1)
            location   = st.selectbox("Location",   LOCATION_OPTIONS)

        with col3:
            condition = st.selectbox("Condition",   CONDITION_OPTIONS)
            garage    = st.selectbox("Garage",      GARAGE_OPTIONS)
            st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button("🔮 PREDICT HOUSE PRICE", use_container_width=True, type="primary")

    if submitted:
        try:
            predicted = predict_price(
                pipeline, area, bedrooms, bathrooms, floors,
                year_built, location, condition, garage
            )
            st.markdown(f"""
            <div class="pred-box">
                <div class="pred-label">🏠 Estimated Selling Price</div>
                <div class="pred-value">{predicted:,.0f}</div>
                <div class="pred-note">Predicted by: {model_name} &nbsp;|&nbsp; Price shown in original dataset units</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 📋 Input Summary")
            inp_df = pd.DataFrame([{
                "Area": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
                "Floors": floors, "Year Built": year_built, "Location": location,
                "Condition": condition, "Garage": garage,
            }])
            st.dataframe(inp_df, use_container_width=True, hide_index=True)

            st.markdown("""
            **How was this prediction made?**  
            The input values were passed through the same preprocessing pipeline used during training
            (numerical scaling + one-hot encoding of categorical features), and then fed to the
            trained regression model to produce the estimated price.
            """)

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ═══════════════════════════════════════════════
# PAGE: ABOUT PROJECT
# ═══════════════════════════════════════════════
elif page == "ℹ️ About Project":
    st.markdown('<p class="section-title">ℹ️ About This Project</p>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📌 Project Info", "⚙️ Technical Details", "🔭 Future Scope & Viva Q&A"])

    with tab1:
        st.markdown("""
### Project Title
**House Price Prediction System Using Machine Learning**

### Introduction
This project is an academic Machine Learning application that predicts house selling prices
using regression algorithms. Users can explore the dataset, visualise trends, compare trained
models, and predict prices through an interactive Streamlit dashboard.

### Problem Statement
Determining the fair market price of a house is complex and subjective. This system uses
historical housing data to build a data-driven model that provides objective price estimates
based on key property attributes.

### Objectives
1. Analyse the house price dataset and understand feature distributions.
2. Preprocess data (encoding, scaling) without data leakage.
3. Train and compare four ML regression algorithms.
4. Select the best model using evaluation metrics.
5. Deploy the model as an interactive web application.

### Dataset Information
| Attribute      | Value |
|----------------|-------|
| File           | House Price Prediction Dataset.csv |
| Total Records  | 2,000 |
| Total Columns  | 10 |
| Input Features | 8 (Area, Bedrooms, Bathrooms, Floors, YearBuilt, Location, Condition, Garage) |
| Target         | Price |
| Missing Values | 0 |
| Duplicate Rows | 0 |

### Limitations
- Predictions are only as good as the training data.
- The dataset contains 2,000 records; a larger dataset may improve accuracy.
- No currency or area unit is specified in the original dataset.
- External factors (interest rates, market trends) are not modelled.

### Technologies Used
- **Python** — programming language
- **Pandas / NumPy** — data manipulation
- **Scikit-learn** — ML algorithms and preprocessing
- **Matplotlib / Seaborn / Plotly** — visualisations
- **Streamlit** — web dashboard
- **Joblib** — model serialisation
        """)

    with tab2:
        st.markdown("""
### System Architecture
```
CSV Dataset
    │
    ▼
Data Loading & Validation (Pandas)
    │
    ▼
Preprocessing Pipeline (ColumnTransformer)
    ├─ Numerical: StandardScaler
    └─ Categorical: OneHotEncoder
    │
    ▼
Train/Test Split (80% / 20%)
    │
    ▼
Model Training
    ├─ Linear Regression
    ├─ Decision Tree Regressor
    ├─ Random Forest Regressor (200 trees)
    └─ Gradient Boosting Regressor (200 estimators)
    │
    ▼
Model Evaluation (MAE, MSE, RMSE, R²)
    │
    ▼
Best Model Selection (highest R²)
    │
    ▼
Save Model with Joblib
    │
    ▼
Streamlit Dashboard
    └─ Prediction Form → Preprocessor → Model → Price Output
```

### ML Algorithms Explained

| Algorithm | Type | Key Strength |
|-----------|------|--------------|
| **Linear Regression** | Parametric | Simple, interpretable, fast |
| **Decision Tree** | Non-parametric | Handles non-linearity, no scaling needed |
| **Random Forest** | Ensemble (bagging) | Reduces overfitting via multiple trees |
| **Gradient Boosting** | Ensemble (boosting) | High accuracy, learns from errors iteratively |

### Preprocessing Pipeline
- **Id** column is excluded (identifier, not a feature).
- **Numerical features** are standardised with `StandardScaler` (mean=0, std=1).
- **Categorical features** (Location, Condition, Garage) are encoded with `OneHotEncoder`.
- The `Pipeline` + `ColumnTransformer` ensures preprocessing is fit **only on training data**
  to prevent data leakage.
        """)

    with tab3:
        st.markdown("### 🔭 Future Scope")
        st.markdown("""
1. Collect larger, real-world datasets for improved generalisation.
2. Add advanced models such as XGBoost, LightGBM, or Neural Networks.
3. Implement hyperparameter tuning (GridSearchCV / RandomizedSearchCV).
4. Add geospatial visualisation (map of house locations and prices).
5. Deploy on a cloud platform (Heroku, AWS, Streamlit Cloud).
6. Build an API endpoint for integration with other systems.
7. Add user authentication and history of predictions.
        """)

        st.markdown("---")
        st.markdown("### 🎓 Viva Questions & Answers")
        qna = [
            ("Q1. What is Machine Learning?",
             "ML is a branch of AI where algorithms learn patterns from data to make predictions or decisions without being explicitly programmed."),
            ("Q2. What is regression?",
             "Regression is a supervised ML task where the model predicts a continuous numerical value (e.g., house price) rather than a category."),
            ("Q3. Why is house price prediction a regression problem?",
             "Because the target variable (Price) is a continuous number, not a discrete class. We want to predict 'how much', not 'which category'."),
            ("Q4. What is Linear Regression?",
             "It models the relationship between features and target as a linear equation (y = mx + c). It is simple and interpretable."),
            ("Q5. What is a Decision Tree Regressor?",
             "It splits the data into subsets based on feature thresholds and predicts the average target value in each leaf node."),
            ("Q6. Why is Random Forest better than a single Decision Tree?",
             "Random Forest trains many trees on random subsets of data/features and averages their predictions, reducing overfitting and variance."),
            ("Q7. What is Gradient Boosting?",
             "An ensemble method that trains models sequentially, where each new model corrects the errors of the previous one, improving accuracy iteratively."),
            ("Q8. What is data preprocessing?",
             "The process of cleaning, transforming, and preparing raw data for ML, including handling missing values, encoding, and scaling."),
            ("Q9. What is One-Hot Encoding?",
             "A technique to convert categorical variables into binary (0/1) columns so ML algorithms can process them numerically."),
            ("Q10. What is StandardScaler?",
             "It standardises numerical features to have mean=0 and standard deviation=1, ensuring all features are on the same scale."),
            ("Q11. What is MAE?",
             "Mean Absolute Error — the average of absolute differences between actual and predicted values. Easy to interpret in the same unit as price."),
            ("Q12. What is RMSE?",
             "Root Mean Squared Error — the square root of the average squared differences. It penalises large errors more than MAE."),
            ("Q13. What is R² Score?",
             "Coefficient of Determination — measures how well the model explains variance in the target. 1.0 = perfect; 0 = model is no better than predicting the mean. It is NOT a classification accuracy."),
            ("Q14. How was the best model selected?",
             "The model with the highest R² score on the test set was chosen as the best model."),
            ("Q15. What is data leakage, and how did you prevent it?",
             "Data leakage is when information from the test set influences training. It was prevented by fitting the preprocessor only on training data using sklearn's Pipeline."),
            ("Q16. What is a Pipeline in scikit-learn?",
             "A Pipeline chains preprocessing steps and the model into a single object, ensuring transformations are applied consistently during training and prediction."),
            ("Q17. Why is the Id column excluded?",
             "It is a unique row identifier with no predictive value for house prices."),
            ("Q18. What is the train/test split used?",
             "80% training, 20% testing, with random_state=42 for reproducibility."),
            ("Q19. How is the model saved and loaded?",
             "Using Joblib, the best pipeline (preprocessor + model) is serialised to best_model.joblib and loaded for predictions without retraining."),
            ("Q20. How does the prediction form work?",
             "User inputs are collected as a Pandas DataFrame, passed through the loaded preprocessing pipeline, and the model outputs a predicted price."),
        ]
        for q, a in qna:
            with st.expander(q):
                st.markdown(a)


