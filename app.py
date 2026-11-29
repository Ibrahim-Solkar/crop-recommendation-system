import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(
    page_title="Smart Kisan — Crop & AI Advisory",
    page_icon="🌾",
    layout="wide",
)

# --- Load Artifacts ---
@st.cache_resource
def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    if not os.path.exists(os.path.join(model_dir, "rf_model.joblib")):
        model_dir = base_dir

    data_dir = os.path.join(base_dir, "data")
    csv_path = os.path.join(data_dir, "Crop_recommendation.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(base_dir, "Crop_recommendation.csv")

    models = {
        "Random Forest": joblib.load(os.path.join(model_dir, "rf_model.joblib")),
        "XGBoost": joblib.load(os.path.join(model_dir, "xgb_model.joblib")),
        "SVM (RBF Kernel)": joblib.load(os.path.join(model_dir, "svm_model.joblib")),
    }
    encoder = joblib.load(os.path.join(model_dir, "label_encoder.joblib"))
    results = pd.read_csv(os.path.join(model_dir, "baseline_results.csv"))
    df = pd.read_csv(csv_path) if os.path.exists(csv_path) else None
    return models, encoder, results, df

models, label_encoder, results_df, dataset_df = load_artifacts()

# --- Farmer-Friendly Soil Presets ---
PRESETS = {
    "Custom Input (Adjust Sliders)": (90.0, 42.0, 43.0, 21.0, 82.0, 6.5, 203.0),
    "🌧️ Wet Monsoon Lowland (High Rainfall)": (85.0, 58.0, 41.0, 22.0, 80.0, 7.0, 226.0),
    "☀️ Dry Semi-Arid Plot (Low Rainfall)": (40.0, 72.0, 77.0, 17.0, 17.0, 7.5, 80.0),
    "🌱 Balanced Black Cotton Soil": (118.0, 46.0, 20.0, 24.0, 80.0, 6.8, 80.0),
    "⛰️ Cool Hill / Orchard Soil": (24.0, 128.0, 196.0, 22.0, 92.0, 5.8, 112.0),
}

GREETINGS = {
    "Simple English": "Namaste! I am your AI Farming Assistant. Ask me anything about soil nutrients, crop selection, fertilizers, or how to read your Soil Health Card.",
    "Hindi (हिंदी)": "नमस्ते! मैं आपका AI कृषि सहायक हूँ। आप मुझसे मिट्टी के पोषक तत्वों (NPK), फसल चुनाव, खाद या सिंचाई के बारे में कोई भी सवाल पूछ सकते हैं।",
    "Marathi (मराठी)": "नमस्कार! मी तुमचा AI कृषी सहाय्यक आहे. तुम्ही मला मातीतील अन्नद्रव्ये (NPK), पीक निवड, खते किंवा पाणी व्यवस्थापनाबद्दल कोणताही प्रश्न विचारू शकता.",
}

LANGUAGE_RULES = {
    "Simple English": "Respond strictly in simple, everyday English.",
    "Hindi (हिंदी)": "Respond strictly in Hindi (Devanagari script, हिंदी). Even if the user types in Hinglish (Roman script), write your full answer in clear, natural Hindi.",
    "Marathi (मराठी)": "Respond strictly in Marathi (Devanagari script, मराठी). Even if the user types in Roman Marathi, write your full answer in clear, natural Marathi.",
}

# --- Header ---
st.title("🌾 Smart Kisan: AI Crop Recommendation & Farming Advisor")
st.markdown(
    "Enter your farm's **Soil Health Card** values and local weather to compare predictions across **3 Machine Learning models** "
    "and get plain-language advice from our **AI Agronomist**."
)

# --- Sidebar: AI Key & Quick Help ---
with st.sidebar:
    st.header("🤖 AI Advisor Settings")
    api_key = st.secrets.get("GEMINI_API_KEY", "") if "GEMINI_API_KEY" in st.secrets else ""
    if not api_key:
        api_key = st.text_input(
            "Enter Gemini API Key (for AI Advice)",
            type="password",
            help="Get a free key from Google AI Studio (aistudio.google.com) or add GEMINI_API_KEY to Streamlit Secrets.",
        )

    language = st.selectbox(
        "Preferred Language for AI Advice",
        ["Simple English", "Hindi (हिंदी)", "Marathi (मराठी)"],
    )

    st.divider()
    st.subheader("📖 Quick Soil Guide for Farmers")
    st.markdown(
        "- **Nitrogen (N):** Helps leaf and stem growth.\n"
        "- **Phosphorus (P):** Builds strong roots and flowers.\n"
        "- **Potassium (K):** Improves disease resistance and grain quality.\n"
        "- **Soil pH:** Below 6.0 is acidic; 6.5–7.5 is neutral (best for most crops); above 8.0 is alkaline."
    )

# --- Main Tabs ---
tab1, tab2, tab3 = st.tabs([
    "🌱 Crop Advisor & AI Suggestions",
    "💬 Ask AI Farming Assistant",
    "📊 3-Model Benchmark & Research Data",
])

# ================= TAB 1: FARMER CROP ADVISOR =================
with tab1:
    preset_choice = st.selectbox(
        "Quick Fill Sample Farm Condition (or choose Custom Input):",
        list(PRESETS.keys()),
    )
    def_n, def_p, def_k, def_temp, def_hum, def_ph, def_rain = PRESETS[preset_choice]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🧪 Soil Nutrients (kg/ha)")
        n = st.slider("Nitrogen (N) — Leaf Growth", 0.0, 140.0, def_n, 1.0)
        p = st.slider("Phosphorus (P) — Root Strength", 5.0, 145.0, def_p, 1.0)
        k = st.slider("Potassium (K) — Crop Immunity", 5.0, 205.0, def_k, 1.0)

    with col2:
        st.markdown("#### 🌦️ Local Weather")
        temperature = st.slider("Temperature (°C)", 8.0, 44.0, def_temp, 0.5)
        humidity = st.slider("Air Humidity (%)", 14.0, 100.0, def_hum, 1.0)

    with col3:
        st.markdown("#### 💧 Soil Acidity & Water")
        ph = st.slider("Soil pH (Acidity / Alkalinity)", 3.5, 10.0, def_ph, 0.1)
        rainfall = st.slider("Seasonal Rainfall (mm)", 20.0, 300.0, def_rain, 1.0)

    if st.button("🚜 Find Best Crop & Get AI Farming Plan", type="primary", use_container_width=True):
        input_df = pd.DataFrame(
            [[n, p, k, temperature, humidity, ph, rainfall]],
            columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        )

        model_rows = []
        votes = []
        for m_name, m_obj in models.items():
            probs = m_obj.predict_proba(input_df)[0]
            best_idx = int(np.argmax(probs))
            crop_name = label_encoder.inverse_transform([best_idx])[0]
            conf = round(float(probs[best_idx]) * 100, 2)
            votes.append(crop_name)
            model_rows.append({
                "Algorithm": m_name,
                "Recommended Crop": crop_name.capitalize(),
                "Confidence (%)": conf,
            })

        consensus_crop = max(set(votes), key=votes.count)
        agreement_count = votes.count(consensus_crop)

        st.divider()
        st.success(
            f"### ✅ Recommended Crop: **{consensus_crop.upper()}** "
            f"({agreement_count}/3 ML Models Agree)"
        )

        res_col1, res_col2 = st.columns([1.1, 1.2])

        with res_col1:
            st.markdown("#### 🤖 Comparison Across All 3 ML Models")
            st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

            rf_probs = models["Random Forest"].predict_proba(input_df)[0]
            top3_idx = np.argsort(rf_probs)[::-1][:3]
            st.markdown("#### 🥈 Alternative Crop Options (Random Forest)")
            alt_df = pd.DataFrame({
                "Rank": ["1st Choice", "2nd Alternative", "3rd Alternative"],
                "Crop": [label_encoder.inverse_transform([i])[0].capitalize() for i in top3_idx],
                "Suitability Score (%)": [round(float(rf_probs[i]) * 100, 1) for i in top3_idx],
            })
            st.dataframe(alt_df, use_container_width=True, hide_index=True)

        with res_col2:
            if dataset_df is not None:
                st.markdown(f"#### 📋 Soil Health Check vs. Ideal **{consensus_crop.capitalize()}** Profile")
                ideal = dataset_df[dataset_df["label"] == consensus_crop].drop(columns=["label"]).mean()
                user_vals = {"N": n, "P": p, "K": k, "temperature": temperature, "humidity": humidity, "ph": ph, "rainfall": rainfall}
                gap_rows = []
                for feat in ["N", "P", "K", "ph", "rainfall"]:
                    u_val = user_vals[feat]
                    i_val = ideal[feat]
                    diff = u_val - i_val
                    if abs(diff) <= 0.2 * max(i_val, 1):
                        status = "✅ Optimal"
                    elif diff < 0:
                        status = "⚠️ Low (Needs Supplement)"
                    else:
                        status = "ℹ️ High"
                    gap_rows.append({
                        "Parameter": feat.upper(),
                        "Your Farm": round(u_val, 1),
                        "Ideal Avg": round(i_val, 1),
                        "Status": status,
                    })
                st.dataframe(pd.DataFrame(gap_rows), use_container_width=True, hide_index=True)

        st.markdown("### 🧠 AI Agronomist Practical Advice")
        if api_key:
            with st.spinner("Generating farmer-friendly cultivation and fertilizer advice..."):
                try:
                    client = genai.Client(api_key=api_key)
                    prompt = f"""
                    You are a friendly, practical agricultural extension officer helping a farmer.
                    LANGUAGE INSTRUCTION: {LANGUAGE_RULES[language]}
                    Use simple, clear bullet points without heavy scientific jargon.

                    Farmer's Soil & Climate Readings:
                    - Nitrogen (N): {n} kg/ha, Phosphorus (P): {p} kg/ha, Potassium (K): {k} kg/ha
                    - Soil pH: {ph}
                    - Temperature: {temperature} °C, Humidity: {humidity}%, Rainfall: {rainfall} mm
                    - Machine Learning Consensus Crop: {consensus_crop.upper()} (agreed by {agreement_count}/3 models)

                    Provide:
                    1. Why {consensus_crop} fits these soil and weather readings (2 short sentences).
                    2. Soil & Fertilizer Action Plan (what to add or adjust based on N, P, K, and pH).
                    3. Water & Crop Care Tip for this rainfall/temperature level.
                    """
                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=prompt,
                    )
                    st.info(response.text)
                except Exception as e:
                    st.warning(f"Could not connect to AI Advisor: {e}")
        else:
            st.info(
                "💡 **Tip:** Enter a free Gemini API key in the left sidebar to automatically generate customized fertilizer, "
                "irrigation, and sowing instructions in English, Hindi, or Marathi for your farm."
            )

# ================= TAB 2: AI FARMING ASSISTANT CHAT =================
with tab2:
    st.subheader("💬 Ask the AI Farming Assistant")
    st.markdown("Ask any question about fertilizers, pest prevention, soil pH correction, or how to use this tool.")

    if "chat_history" not in st.session_state or st.session_state.get("last_lang") != language:
        st.session_state.last_lang = language
        st.session_state.chat_history = [
            {"role": "assistant", "content": GREETINGS[language]}
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Type your farming question here (e.g., 'rice ke liye kitna paani ki zarurat hai')...")
    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            if not api_key:
                reply = "Please add your Gemini API Key in the left sidebar so I can answer your farming questions."
                st.warning(reply)
            else:
                try:
                    client = genai.Client(api_key=api_key)
                    chat_prompt = (
                        f"You are a helpful agricultural assistant for farmers. "
                        f"LANGUAGE INSTRUCTION: {LANGUAGE_RULES[language]} "
                        f"Give practical, safe farming steps in clear bullet points. Question: {user_q}"
                    )
                    res = client.models.generate_content(model="gemini-3.8-flash", contents=chat_prompt)
                    reply = res.text
                    st.markdown(reply)
                except Exception as e:
                    reply = f"Error reaching AI service: {e}"
                    st.error(reply)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})

# ================= TAB 3: MODEL BENCHMARK & RESEARCH =================
with tab3:
    st.subheader("Stratified 5-Fold Cross-Validation Benchmark (2,200 Samples, 22 Crops)")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Feature Importance (Random Forest)")
        features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        importances = models["Random Forest"].feature_importances_
        fi_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values(by="Importance")

        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(fi_df["Feature"], fi_df["Importance"], color="#2e7d32")
        ax.set_xlabel("Relative Importance Score")
        st.pyplot(fig)

    with col_b:
        if dataset_df is not None:
            st.subheader("Crop Profile Lookup (Dataset Explorer)")
            selected_crop = st.selectbox("Inspect Ideal Conditions for Crop:", sorted(dataset_df["label"].unique()))
            crop_stats = dataset_df[dataset_df["label"] == selected_crop].drop(columns=["label"]).agg(["min", "mean", "max"]).round(2)
            st.dataframe(crop_stats, use_container_width=True)
