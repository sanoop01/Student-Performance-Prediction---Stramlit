import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# Set page configuration
st.set_page_config(
    page_title="Student Academic Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and scaler
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('student_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler, None
    except Exception as e:
        return None, None, str(e)

model, scaler, error_msg = load_assets()

# Sidebar Setup
st.sidebar.markdown("<h2 style='text-align: center;'>🎓 Student Predict</h2>", unsafe_allow_html=True)
st.sidebar.write("Predict student risk levels and performance categories using state-of-the-art Random Forest models.")

if error_msg:
    st.sidebar.error(f"⚠️ Error loading assets: {error_msg}")
else:
    st.sidebar.success("✅ Prediction Engine Active")

st.sidebar.markdown("---")
st.sidebar.subheader("App Navigation")
app_mode = st.sidebar.radio("Go to:", [
    "HTML Web App Predictor", 
    "Native Streamlit Form", 
    "Batch Dataset Predictor", 
    "Model Insights"
])

if app_mode == "HTML Web App Predictor":
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            html_code = f.read()
        st.components.v1.html(html_code, height=1300, scrolling=True)
    else:
        st.error("❌ index.html file not found in directory!")

elif app_mode == "Native Streamlit Form":
    st.markdown("<h1 style='text-align: center; color: #4F46E5;'>Single Student Predictor</h1>", unsafe_allow_html=True)
    st.write("Fill in the fields below to analyze academic progress and predict student performance.")

    if error_msg:
        st.error(f"🛑 Could not launch prediction engine! Details: {error_msg}")
    else:
        with st.form("student_form"):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("##### 📚 Academic Metrics")
                studied_credits = st.slider("Studied Credits (Current Semester)", min_value=0, max_value=300, value=60, step=10)
                avg_score = st.slider("Average Assessment Score (%)", min_value=0.0, max_value=100.0, value=75.0, step=0.5)
                total_clicks = st.number_input("Total VLE/System Clicks", min_value=0.0, max_value=10000.0, value=1000.0, step=50.0)

            with col2:
                st.markdown("##### 👥 Behavior & Profiling")
                engagement_level_raw = st.selectbox("Engagement Level Category", ["High", "Medium", "Low"], index=1)
                performance_level_raw = st.selectbox("Performance Level Category", ["High", "Medium", "Low"], index=1)
                risk_level_raw = st.selectbox("Current Risk Level Assessment", ["Safe", "Low Risk", "High Risk", "Very High Risk"], index=0)

            st.markdown("---")
            col3, col4 = st.columns(2)
            with col3:
                pass_flag_raw = st.radio("Has the student passed all core milestones so far?", ["Yes", "No"], index=0, horizontal=True)
            with col4:
                dropout_flag_raw = st.radio("Is the student flagged at high danger of dropping out?", ["No", "Yes"], index=0, horizontal=True)

            submit_button = st.form_submit_button("Run Prediction & Analytics", use_container_width=True)

        if submit_button:
            engagement_map = {"High": 0, "Low": 1, "Medium": 2}
            performance_map = {"High": 0, "Low": 1, "Medium": 2}
            risk_map = {"High Risk": 0, "Low Risk": 1, "Safe": 2, "Very High Risk": 3}

            engagement_val = engagement_map[engagement_level_raw]
            performance_val = performance_map[performance_level_raw]
            risk_val = risk_map[risk_level_raw]

            pass_val = 1 if pass_flag_raw == "Yes" else 0
            dropout_val = 1 if dropout_flag_raw == "Yes" else 0

            feature_names = ['studied_credits', 'total_clicks', 'avg_score', 'engagement_level', 'performance_level', 'risk_level', 'pass_flag', 'dropout_flag']
            feature_df = pd.DataFrame([[
                float(studied_credits), float(total_clicks), float(avg_score),
                float(engagement_val), float(performance_val), float(risk_val),
                float(pass_val), float(dropout_val)
            ]], columns=feature_names)

            feature_vector_scaled = scaler.transform(feature_df)
            prediction = model.predict(feature_vector_scaled)
            probabilities = model.predict_proba(feature_vector_scaled)[0]

            if dropout_val == 1:
                prediction[0] = 3
                probabilities = np.array([0.0, 0.0, 0.0, 1.0])
            elif pass_val == 0:
                prediction[0] = 1
                probabilities = np.array([0.0, 1.0, 0.0, 0.0])

            result_map = {
                0: {"label": "Pass", "gradient": "linear-gradient(135deg, #34D399 0%, #059669 100%)", "desc": "On track for success! The student shows top performance and consistent involvement."},
                1: {"label": "Fail", "gradient": "linear-gradient(135deg, #F87171 0%, #DC2626 100%)", "desc": "Critically at risk! The current trajectory suggests high academic distress or failed core milestones."},
                2: {"label": "Pass", "gradient": "linear-gradient(135deg, #34D399 0%, #059669 100%)", "desc": "On track for success. The student shows consistent involvement and stable assessment scores."},
                3: {"label": "Fail", "gradient": "linear-gradient(135deg, #F87171 0%, #DC2626 100%)", "desc": "Critically at risk! Student is flagged at high danger of dropping out. Direct intervention is recommended."}
            }

            res = result_map.get(prediction[0], {"label": "Unknown", "gradient": "linear-gradient(135deg, #6B7280 0%, #374151 100%)", "desc": "No description available."})

            st.markdown(f"""
            <div style="border-radius: 16px; padding: 2.2rem; text-align: center; margin-top: 1rem; color: white; background: {res['gradient']};">
                <div style="font-size: 1.1rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; opacity: 0.9;">Predicted Academic Outcome</div>
                <div style="font-size: 3.2rem; font-weight: 800; margin: 0.5rem 0;">{res['label']}</div>
                <div style="font-size: 1rem; opacity: 0.95;">{res['desc']}</div>
            </div>
            """, unsafe_allow_html=True)

            pass_prob_val = float(probabilities[0] + probabilities[2])
            fail_prob_val = float(probabilities[1] + probabilities[3])

            c1, c2 = st.columns(2)
            with c1:
                st.metric(label="Pass Probability ", value=f"{pass_prob_val * 100:.1f}%")
                st.progress(min(max(pass_prob_val, 0.0), 1.0))
            with c2:
                st.metric(label="Fail Probability", value=f"{fail_prob_val * 100:.1f}%")
                st.progress(min(max(fail_prob_val, 0.0), 1.0))

elif app_mode == "Batch Dataset Predictor":
    st.markdown("### 📁 Batch Prediction Engine")
    st.write("Upload a CSV file containing records of students to evaluate outcomes in bulk.")

    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("✅ Dataset uploaded successfully!")

            required_cols = ['studied_credits', 'total_clicks', 'avg_score', 'engagement_level', 'performance_level', 'risk_level', 'pass_flag', 'dropout_flag']
            missing_cols = [c for c in required_cols if c not in df.columns]

            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
            else:
                st.dataframe(df.head(), use_container_width=True)

                if st.button("Generate Bulk Predictions", use_container_width=True):
                    processed_df = df.copy()
                    engagement_map = {"High": 0, "Low": 1, "Medium": 2}
                    performance_map = {"High": 0, "Low": 1, "Medium": 2}
                    risk_map = {"High Risk": 0, "Low Risk": 1, "Safe": 2, "Very High Risk": 3}

                    processed_df['engagement_val'] = processed_df['engagement_level'].astype(str).str.strip().str.title().map(engagement_map).fillna(2)
                    processed_df['performance_val'] = processed_df['performance_level'].astype(str).str.strip().str.title().map(performance_map).fillna(2)
                    processed_df['risk_val'] = processed_df['risk_level'].astype(str).str.strip().str.title().map(risk_map).fillna(2)
                    processed_df['pass_val'] = pd.to_numeric(processed_df['pass_flag']).fillna(1)
                    processed_df['dropout_val'] = pd.to_numeric(processed_df['dropout_flag']).fillna(0)

                    X_batch = processed_df[['studied_credits', 'total_clicks', 'avg_score', 'engagement_val', 'performance_val', 'risk_val', 'pass_val', 'dropout_val']]
                    X_batch.columns = required_cols

                    X_batch_scaled = scaler.transform(X_batch)
                    batch_preds = model.predict(X_batch_scaled)
                    batch_probs = model.predict_proba(X_batch_scaled)

                    outcomes = []
                    for idx in range(len(batch_preds)):
                        if processed_df.iloc[idx]['dropout_val'] == 1 or processed_df.iloc[idx]['pass_val'] == 0:
                            outcomes.append("Fail")
                        else:
                            p = batch_preds[idx]
                            outcomes.append("Pass" if p in [0, 2] else "Fail")

                    df['Predicted_Outcome'] = outcomes
                    st.success("🎉 Bulk predictions generated!")
                    st.dataframe(df.head(10), use_container_width=True)

                    csv_data = df.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Dataset with Predictions", data=csv_data, file_name="student_predictions.csv", mime="text/csv", use_container_width=True)

        except Exception as e:
            st.error(f"❌ Error parsing file: {str(e)}")

elif app_mode == "Model Insights":
    st.markdown("### 💡 Model Insights & Academic Guidance")
    st.markdown("""
    This machine learning system is backed by a **Random Forest Classifier** trained on student course engagement logs.
    
    * **Average Assessment Score**: Strongest predictor for overall performance.
    * **VLE Interaction (Clicks)**: Digital attendance tracker measuring portal activity.
    * **Pass Flag & Dropout Flag**: Crucial indicators for identifying early academic distress.
    """)
    st.markdown("---")
    st.write("**Target Class Outcomes:**")
    st.code("Pass\nFail")
