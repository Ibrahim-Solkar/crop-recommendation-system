import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
)

# Load trained model artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_crop_model.joblib")
    encoder = joblib.load("models/label_encoder.joblib")
    results = pd.read_csv("models/baseline_results.csv")
    return model, encoder, results

model, label_encoder, results_df = load_artifacts()

st.title("🌱 Intelligent Crop Recommendation System")
st.markdown(
    "Predict the optimal crop based on soil macronutrients (**N, P, K**), "
    "acidity (**pH**), and local climate (**Temperature, Humidity, Rainfall**)."
)

tab1, tab2 = st.tabs(["🔍 Crop Predictor", "📊 Model Performance & Insights"])

with tab1:
    st.subheader("Enter Soil & Weather Parameters")
    col1, col2, col3 = st.columns(3)

    with col1:
        n = st.number_input("Nitrogen (N) [kg/ha]", min_value=0.0, max_value=140.0, value=90.0, step=1.0)
        p = st.number_input("Phosphorus (P) [kg/ha]", min_value=5.0, max_value=145.0, value=42.0, step=1.0)
        k = st.number_input("Potassium (K) [kg/ha]", min_value=5.0, max_value=205.0, value=43.0, step=1.0)

    with col2:
        temperature = st.number_input("Temperature [°C]", min_value=8.0, max_value=44.0, value=21.0, step=0.5)
        humidity = st.number_input("Relative Humidity [%]", min_value=14.0, max_value=100.0, value=82.0, step=1.0)

    with col3:
        ph = st.number_input("Soil pH", min_value=3.5, max_value=10.0, value=6.5, step=0.1)
        rainfall = st.number_input("Rainfall [mm]", min_value=20.0, max_value=300.0, value=203.0, step=1.0)

    if st.button("Recommend Best Crop", type="primary"):
        input_df = pd.DataFrame(
            [[n, p, k, temperature, humidity, ph, rainfall]],
            columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        )

        # Get probabilities for all 22 crops
        probs = model.predict_proba(input_df)[0]
        top3_idx = np.argsort(probs)[::-1][:3]
        top3_crops = label_encoder.inverse_transform(top3_idx)
        top3_scores = probs[top3_idx] * 100

        st.success(f"### Recommended Crop: **{top3_crops[0].upper()}** ({top3_scores[0]:.1f}% confidence)")

        st.write("**Top 3 Candidate Crops:**")
        top3_df = pd.DataFrame({
            "Rank": ["1st", "2nd", "3rd"],
            "Crop": [c.capitalize() for c in top3_crops],
            "Confidence (%)": [round(s, 2) for s in top3_scores],
        })
        st.dataframe(top3_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Stratified 5-Fold Cross-Validation Results")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.subheader("Feature Importance (Random Forest)")
    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    importances = model.feature_importances_
    fi_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values(by="Importance")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(fi_df["Feature"], fi_df["Importance"], color="#2e7d32")
    ax.set_xlabel("Relative Importance Score")
    ax.set_title("Which Soil & Weather Factors Matter Most?")
    st.pyplot(fig)