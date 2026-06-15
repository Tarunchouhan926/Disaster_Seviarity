import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Set Page Configuration
st.set_page_config(
    page_title="Major Disaster Prediction Portal",
    page_icon="🚨",
    layout="centered"
)

# 2. Load the Pre-trained Pipeline Model
@st.cache_resource
def load_model():
    # Make sure to save your best pipeline as 'best_disaster_model.pkl' after running training
    try:
        return joblib.load("model.pkl")
    except FileNotFoundError:
        st.error("⚠️ 'best_disaster_model.pkl' not found. Please run your training script first and export your best Pipeline.")
        return None

model = load_model()

# 3. UI App Header
st.title("🚨 Major Disaster Classification Engine")
st.write("Provide the contextual disaster metrics below to evaluate whether the incident constitutes a **Major Disaster**.")
st.markdown("---")

# 4. Define Input UI form based on your specific Dataset features
if model is not None:
    with st.form("disaster_form"):
        st.subheader("📋 Event Categorization & Location")
        col1, col2 = st.columns(2)
        
        with col1:
            disaster_type = st.selectbox(
                "Disaster Type",
                options=["Earthquake", "Flood", "Hurricane", "Wildfire", "Tornado", "Tsunami", "Volcano"]
            )
            latitude = st.number_input("Latitude", value=0.0000, format="%.4f")
            
        with col2:
            location = st.text_input("Location / Region Name", value="Region A")
            longitude = st.number_input("Longitude", value=0.0000, format="%.4f")

        st.markdown("---")
        st.subheader("📊 Impact & Severity Scale Indices")
        col3, col4 = st.columns(2)
        
        with col3:
            severity_level = st.slider("Severity Level Index", min_value=1, max_value=10, value=5)
            affected_population = st.number_input("Affected Population Size", min_value=0, value=1500, step=100)
            infrastructure_damage_index = st.slider("Infrastructure Damage Index", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
            
        with col4:
            estimated_economic_loss_usd = st.number_input("Estimated Economic Loss ($ USD)", min_value=0.0, value=50000.0, step=5000.0)
            response_time_hours = st.number_input("Response Time (Hours)", min_value=0.0, value=2.5, step=0.5)
            aid_provided = st.selectbox("Aid Provided Status", options=["Yes", "No", "Partial", "Pending"])

        # Form Submit Button
        submit_btn = st.form_submit_button("Run Classification Analysis")

    # 5. Handle Prediction Processing
    if submit_btn:
        # Reconstruct exactly matching DataFrame features for the ColumnTransformer
        input_data = pd.DataFrame([{
            "disaster_type": disaster_type,
            "location": location,
            "latitude": latitude,
            "longitude": longitude,
            "severity_level": severity_level,
            "affected_population": affected_population,
            "estimated_economic_loss_usd": estimated_economic_loss_usd,
            "response_time_hours": response_time_hours,
            "aid_provided": aid_provided,
            "infrastructure_damage_index": infrastructure_damage_index
        }])
        
        # Calculate Prediction Metrics
        try:
            prediction = model.predict(input_data)[0]
            
            # Use predict_proba if the selected final underlying estimator supports it
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_data)[0]
                confidence = probabilities[prediction] * 100
            else:
                confidence = None

            # 6. Display Result Outputs to End User
            st.markdown("### 🔍 Model Evaluation Output")
            if prediction == 1:
                st.error(f"🔴 **Classification result: MAJOR DISASTER ALERT**")
                if confidence:
                    st.progress(float(confidence / 100))
                    st.caption(f"Model Confidence Rate: {confidence:.2f}%")
            else:
                st.success(f"🟢 **Classification result: Standard/Minor Event**")
                if confidence:
                    st.progress(float(confidence / 100))
                    st.caption(f"Model Confidence Rate: {confidence:.2f}%")
                    
        except Exception as e:
            st.error(f"An unexpected data structure error popped up during transformation: {str(e)}")