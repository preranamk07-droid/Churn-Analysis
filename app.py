import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load model, scaler, and feature columns
model = pickle.load(open('churn_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
feature_columns = pickle.load(open('feature_columns.pkl', 'rb'))

# Also load the original data to get categorical columns info
df_original = pd.read_csv('churndata.csv')

st.set_page_config(page_title="Churn Predictor", layout="wide")

st.title("🚀 Customer Churn Prediction")
st.markdown("Enter customer details to predict churn probability:")
st.markdown("---")

# Create input form
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 20, 120, 50)

with col2:
    total_charges = st.slider("Total Charges ($)", 0, 8700, 1000)
    contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

# Prediction button
if st.button("🔮 Predict Churn", use_container_width=True):
    try:
        # Create DataFrame with user inputs (matching original column names)
        input_df = pd.DataFrame({
            'tenure': [tenure],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges],
            'Contract': [contract_type]
        })
        
        # Get all numeric columns from original data
        numeric_cols = df_original.select_dtypes(include=['int64', 'float64']).columns
        categorical_cols = df_original.select_dtypes(include=['object']).columns
        
        # Create a template with all original columns (set to dummy values for missing ones)
        full_input = pd.DataFrame(0, index=[0], columns=df_original.drop('Churn', axis=1).columns)
        
        # Fill in the user inputs
        full_input['tenure'] = tenure
        full_input['MonthlyCharges'] = monthly_charges
        full_input['TotalCharges'] = total_charges
        full_input['Contract'] = contract_type
        
        # One-hot encode categorical variables (same as training)
        input_encoded = pd.get_dummies(full_input, drop_first=True)
        
        # Ensure all training columns are present
        for col in feature_columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        
        # Reorder to match training feature order
        input_encoded = input_encoded[feature_columns]
        
        # Scale the input
        input_scaled = scaler.transform(input_encoded)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        st.markdown("---")
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ HIGH CHURN RISK")
            else:
                st.success("✅ LOW CHURN RISK")
        
        with col2:
            st.metric("Churn Probability", f"{probability[1]:.1%}")
        
        # Show recommendation
        st.markdown("---")
        if prediction == 1:
            st.warning("**📌 Recommendation:** Consider special retention offers or personal outreach to this customer.")
        else:
            st.info("**📌 Recommendation:** Continue providing excellent service to maintain customer satisfaction.")
    
    except Exception as e:
        st.error(f"Error in prediction: {str(e)}")
        st.write("Please check your inputs and try again.")

# Sidebar with info
with st.sidebar:
    st.header("📊 About This Model")
    st.write("""
    This model predicts customer churn for telecom companies.
    
    **Key Insights:**
    - Month-to-month contracts have higher churn risk
    - Higher monthly charges correlate with churn
    - Longer tenure reduces churn likelihood
    """)