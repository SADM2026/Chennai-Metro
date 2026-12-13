import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configure app
st.set_page_config(page_title="Metro Ridership Classifier", layout="centered")
st.title("🚇 Metro Ridership Target Classifier")
st.write("Enter ridership statistics below to predict if the total passenger flow will be **High** or **Standard/Low**.")

try:
    # Load model configuration
    payload = joblib.load('model.sav')
    model = payload['model']
    median_flow = payload['median_flow']
    features = payload['features']
except Exception as e:
    st.error(f"Error loading model.sav: {e}")
    st.stop()

# Dynamic form input for features
st.subheader("Input Monthly Ridership Statistics")
inputs = {}

col1, col2 = st.columns(2)
for i, col_name in enumerate(features):
    # Divide into columns for layout balance
    target_col = col1 if i % 2 == 0 else col2
    with target_col:
        # Set realistic defaults depending on values or percentage signs
        if "Percentage" in col_name or "%" in col_name:
            inputs[col_name] = st.number_input(f"{col_name}", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
        else:
            inputs[col_name] = st.number_input(f"{col_name} (Counts)", min_value=0, value=1000000, step=10000)

# Convert inputs to DataFrame matching original training dimensions
input_df = pd.DataFrame([inputs])

if st.button("Classify Passenger Flow"):
    try:
        # The model directly outputs continuous threshold prediction
        pred_continuous = model.predict(input_df)[0]
        # Classify based on 0.5 boundary
        prediction = 1 if pred_continuous >= 0.5 else 0
        
        st.write("--- ")
        if prediction == 1:
            st.success(f"📈 Predicted Category: **HIGH PASSENGER FLOW** (Above or equal to median of {median_flow:,.0f})")
        else:
            st.info(f"📉 Predicted Category: **STANDARD/LOW PASSENGER FLOW** (Below median of {median_flow:,.0f})")
            
        st.caption(f"Continuous Model Output Probability Score: {pred_continuous:.4f}")
    except Exception as e:
        st.error(f"Error making prediction: {e}")
