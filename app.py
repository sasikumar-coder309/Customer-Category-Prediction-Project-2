# Customer Category Prediction using KNN

# Step 1 - Import libraries
import streamlit as st
import pandas as pd
import joblib

# Step 2 - Page configuration
st.set_page_config(
    page_title="Customer Category Prediction",
    page_icon="🛒",
    layout="centered"
)

# Step 3 - Load complete model
complete_model = joblib.load("customer_knn_model.pkl")


scaler = complete_model['scaler']
model = complete_model['model']

# Step 4 - Application title
st.title("🛒 Customer Category Prediction")
st.write("KNN Classification")

st.divider()

# Step 5 - Get customer details
st.subheader("Enter Customer Details")

income = st.number_input(
    "Annual Income (₹ Lakhs)",
    min_value=0.0,
    value=8.0,
    step=1.0
)

spending_score = st.number_input(
    "Spending Score",
    min_value=0,
    max_value=100,
    value=52
)

# Step 6 - Prediction
if st.button("Predict Customer Category"):

    input_data = pd.DataFrame({
        'Annual_Income': [income],
        'Spending_Score': [spending_score]
    })

    # Step 7 - Scale input
    input_scaled = scaler.transform(input_data)

    # Step 8 - Predict category
    prediction = model.predict(input_scaled)

    # Step 9 - Display result
    st.subheader("Prediction Result")

    if prediction[0] == "Low":
        st.info("Customer Category: Low")

    elif prediction[0] == "Medium":
        st.warning("Customer Category: Medium")

    else:
        st.success("Customer Category: High")
