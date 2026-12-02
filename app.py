import json 
import joblib
import pandas as pd
from pathlib import Path  
import streamlit as st 

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"
META_PATH = ROOT /"artifacts" / "model_metadata.json"

st.set_page_config(page_title = "Insurance Cost Prediction",
                   page_icon = "📊", layout = "wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

st.title("📊 Medical Insurance Cost Prediction")
st.caption("Multiple Linear Regression • Ridge Regression • Model-assisted estimate")

model = load_model()
if model is None:
    st.error("Trained model not found. Run 'python -m src.train' first.")
    st.stop()
    
with open(META_PATH) as f:
    metadata = json.load(f)

st.sidebar.header("Person details")
age = st.sidebar.slider("Age", 18, 100, 35)
sex = st.sidebar.selectbox("Sex", ["male","female"])
bmi = st.sidebar.number_input("BMI", min_value = 10.0,
                              max_value = 70.0, value = 27.5, step = 0.1)

children = st.sidebar.slider("Number of Children", 0, 10, 2)
smoker = st.sidebar.selectbox("Smoker", ['no','yes'])
region = st.sidebar.selectbox("Region",
                               ["southwest", "southeast", "northwest", "northeast"])

input_df = pd.DataFrame([{
    "age": age, "sex": sex, "bmi": bmi,
    "children": children, "smoker": smoker, "region": region
}])

left, right = st.columns([1,1])

with left:
    st.subheader("Input Summary")
    st.dataframe(input_df, use_container_width = True, hide_index = True)
    
    with right:
        st.subheader("Estimated Annual Charges")
        if st.button("Predict Insurance Charges",
                     type = "primary", use_container_width = True):
            prediction = float(model.predict(input_df)[0])
            st.metric("Prediction charges", f"${prediction:,.2f}")
            st.info("This is a statistical estimate from the training dataset,"
                    "not an insurer quota or a medical/finance guarantee,")
            
st.divider()
st.subheader("Model Information")

m1,m2,m3 = st.columns(3)
m1.metric("Selected Model", metadata.get("model_name","Unknown"))
m2.metric("Ridge alpha", metadata.get("best_ridge_alpha", "N/A"))
m3.metric("CV RMSE", f"${metadata.get("cv_best_rmse", float('nan')):,.0f}")

st.caption(
    "Education project. Predictions refleact pattern in the supplied"
    "historical dataset and may not generalize to every person or market."
    
)
            
            