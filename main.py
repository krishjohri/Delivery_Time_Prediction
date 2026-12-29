import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Food Delivery Time Prediction App
# Keep these three files in the same folder as main.py:
#   best_rf_model.pkl
#   preprocessing_assets.pkl
#   Food_Delivery_Times.csv
# ---------------------------------------------------------

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_rf_model.pkl"
ASSETS_PATH = BASE_DIR / "preprocessing_assets.pkl"
DATA_PATH = BASE_DIR / "Food_Delivery_Times.csv"


@st.cache_resource
def load_model_and_assets():
    with open(MODEL_PATH, "rb") as file:
        rf_model = pickle.load(file)
    with open(ASSETS_PATH, "rb") as file:
        preprocessing = pickle.load(file)
    return rf_model, preprocessing


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    # Order_ID is an identifier, not a useful prediction feature.
    return data.drop(columns=["Order_ID"], errors="ignore")


# --------------------------- Styling ---------------------------
st.markdown(
    """
    <style>
      .stApp { background: #f5f7fb; }
      .block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; }
      .hero {
        padding: 1.55rem 1.8rem; border-radius: 18px;
        background: linear-gradient(115deg, #172554 0%, #1d4ed8 58%, #0f766e 100%);
        color: white; margin-bottom: 1.2rem;
      }
      .hero h1 { color: white; margin: 0; font-size: 2.05rem; }
      .hero p { color: #e0eaff; margin: .45rem 0 0 0; font-size: 1rem; }
      .info-card {
        background: white; border: 1px solid #e5eaf2; border-radius: 14px;
        padding: 1rem 1.1rem; min-height: 105px;
      }
      .info-card h3 { margin: 0; font-size: 1.45rem; color: #172554; }
      .info-card p { margin: .25rem 0 0 0; color: #64748b; font-size: .88rem; }
      .prediction {
        background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 16px;
        padding: 1.35rem; text-align: center;
      }
      .prediction .value { color: #047857; font-size: 2.6rem; font-weight: 800; }
      .prediction .label { color: #065f46; font-size: 1rem; }
      div[data-testid="stMetric"] {
        background: white; border: 1px solid #e5eaf2;
        padding: 12px 15px; border-radius: 12px;
      }
      h2, h3 { color: #172554; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🍔 Food Delivery Time Predictor</h1>
      <p>Estimate delivery duration using your trained Random Forest regression model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Check the required files before trying to load them.
missing = [p.name for p in [MODEL_PATH, ASSETS_PATH, DATA_PATH] if not p.exists()]
if missing:
    st.error("Required file(s) not found: " + ", ".join(missing))
    st.info(
        "Place best_rf_model.pkl, preprocessing_assets.pkl and "
        "Food_Delivery_Times.csv in the same folder as main.py, then run the app again."
    )
    st.stop()

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, assets = load_model_and_assets()
    data = load_data()
except Exception as exc:
    st.error(f"Could not load the model, preprocessing files or CSV: {exc}")
    st.stop()

scaler = assets["scaler"]
le_weather = assets["le_weather"]
le_traffic = assets["le_traffic"]

# These are the exact features stored in the supplied trained model.
model_features = list(getattr(model, "feature_names_in_", []))
expected_features = [
    "Distance_km",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
    "Weather",
    "Traffic_Level",
]
if model_features and model_features != expected_features:
    st.error(
        "The supplied model has an unexpected feature order. "
        f"Model expects: {model_features}"
    )
    st.stop()

# --------------------------- Sidebar prediction form ---------------------------
st.sidebar.title("🛵 Predict delivery time")
st.sidebar.caption("Enter the order conditions below.")

with st.sidebar.form("prediction_form"):
    distance = st.number_input(
        "Delivery distance (km)", min_value=0.1, max_value=100.0,
        value=7.5, step=0.1
    )
    preparation = st.number_input(
        "Food preparation time (minutes)", min_value=0, max_value=300,
        value=15, step=1
    )
    experience = st.number_input(
        "Courier experience (years)", min_value=0.0, max_value=50.0,
        value=2.0, step=0.5
    )
    weather = st.selectbox("Weather", list(le_weather.classes_))
    traffic = st.selectbox("Traffic level", list(le_traffic.classes_))
    predict_button = st.form_submit_button("✨ Predict delivery time", use_container_width=True)

if predict_button:
    try:
        numeric_input = pd.DataFrame(
            [[distance, preparation, experience]],
            columns=["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"],
        )
        scaled_values = scaler.transform(numeric_input)[0]

        # Preserve the same feature names and order used to train the model.
        model_input = pd.DataFrame(
            [[
                scaled_values[0],
                scaled_values[1],
                scaled_values[2],
                int(le_weather.transform([weather])[0]),
                int(le_traffic.transform([traffic])[0]),
            ]],
            columns=expected_features,
        )
        prediction = float(model.predict(model_input)[0])
        st.session_state["last_prediction"] = max(0.0, prediction)
        st.session_state["last_inputs"] = {
            "Distance": distance,
            "Preparation time": preparation,
            "Courier experience": experience,
            "Weather": weather,
            "Traffic": traffic,
        }
    except Exception as exc:
        st.sidebar.error(f"Prediction failed: {exc}")

# --------------------------- Main content ---------------------------
tab_predict, tab_data, tab_about = st.tabs(
    ["🎯 Prediction", "📊 Dataset overview", "ℹ️ Model & columns"]
)

with tab_predict:
    st.subheader("Your delivery estimate")
    if "last_prediction" in st.session_state:
        result = st.session_state["last_prediction"]
        st.markdown(
            f"""
            <div class="prediction">
              <div class="label">Estimated food delivery time</div>
              <div class="value">{result:.1f} minutes</div>
              <div class="label">Approximately {int(round(result))} minutes</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("**Input details**")
        st.json(st.session_state.get("last_inputs", {}))
        st.caption(
            "This is a machine-learning estimate, not a guaranteed delivery time. "
            "Actual delivery can vary."
        )
    else:
        st.info("Enter the order details in the left sidebar and click **Predict delivery time**.")
        st.markdown(
            """
            **How it works**
            1. Enter distance, preparation time and courier experience.
            2. Select weather and traffic conditions.
            3. The saved preprocessing objects scale numeric inputs and encode categories.
            4. The trained Random Forest model estimates delivery time.
            """
        )

with tab_data:
    st.subheader("Dataset at a glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", f"{len(data):,}")
    c2.metric("Columns shown", len(data.columns))
    c3.metric("Missing values", int(data.isna().sum().sum()))
    target_name = "Delivery_Time_min"
    c4.metric("Average delivery", f"{data[target_name].mean():.1f} min" if target_name in data else "N/A")

    st.markdown("#### Dataset preview")
    st.dataframe(data.head(20), use_container_width=True, hide_index=True)

    st.markdown("#### Numeric summary")
    st.dataframe(data.describe().round(2), use_container_width=True)

    if target_name in data.columns:
        st.markdown("#### Delivery time distribution")
        st.bar_chart(
            data[target_name].value_counts().sort_index(),
            x_label="Delivery time (minutes)",
            y_label="Number of orders",
        )

    st.download_button(
        "⬇️ Download dataset without Order_ID",
        data.to_csv(index=False).encode("utf-8"),
        file_name="food_delivery_data_without_order_id.csv",
        mime="text/csv",
    )

with tab_about:
    st.subheader("Understanding the dataset columns")
    descriptions = {
        "Distance_km": "Distance between the restaurant and delivery destination, in kilometres.",
        "Weather": "Weather condition during delivery (for example, Clear, Rainy or Foggy).",
        "Traffic_Level": "Traffic condition (Low, Medium or High).",
        "Time_of_Day": "Time period of the order, such as morning, afternoon, evening or night (depending on the dataset values).",
        "Vehicle_Type": "Type of vehicle used by the courier.",
        "Preparation_Time_min": "Time taken by the restaurant to prepare the food, in minutes.",
        "Courier_Experience_yrs": "Courier's delivery experience, in years.",
        "Delivery_Time_min": "Target column: actual delivery duration in minutes. This is what the model predicts.",
    }
    column_rows = []
    for col in data.columns:
        column_rows.append({
            "Column": col,
            "Meaning": descriptions.get(col, "Column included in the supplied dataset."),
            "Role": "Target" if col == target_name else (
                "Used by supplied model" if col in expected_features else "Present in CSV; not used by supplied model"
            ),
        })
    st.dataframe(pd.DataFrame(column_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Important: features in your supplied model")
    st.success(
        "The supplied Random Forest model was trained with exactly five features: "
        "Distance_km, Preparation_Time_min, Courier_Experience_yrs, Weather and Traffic_Level."
    )
    st.warning(
        "Time_of_Day and Vehicle_Type are present in the CSV, but they are not inputs to "
        "the supplied trained model. They cannot influence its predictions unless the model "
        "is retrained using those columns. Order_ID is removed because it is only an identifier."
    )

    st.markdown("#### Preprocessing used")
    st.write(
        "- StandardScaler is applied to Distance_km, Preparation_Time_min and Courier_Experience_yrs.\n"
        "- The saved LabelEncoder objects encode Weather and Traffic_Level.\n"
        "- The processed five features are passed to the saved Random Forest regressor."
    )

st.divider()
st.caption("Food Delivery Time Prediction • Streamlit • Random Forest Regression")
