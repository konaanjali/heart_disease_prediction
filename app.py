import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="centered")

BASE = Path(__file__).parent
MODEL_PATH = BASE / "heart_model.joblib"
INFO_PATH = BASE / "model_info.json"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    return json.loads(INFO_PATH.read_text())


if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error("Model files not found. Run the notebook first so it creates "
             "`heart_model.joblib` and `model_info.json`, then put them next to `app.py`.")
    st.stop()

model = load_model()
info = load_info()

# Labels shown to the user -> values the model was trained on
SEX = {"M": "Male", "F": "Female"}
CHEST_PAIN = {
    "ATA": "Atypical angina",
    "NAP": "Non-anginal pain",
    "ASY": "Asymptomatic",
    "TA": "Typical angina",
}
RESTING_ECG = {
    "Normal": "Normal",
    "ST": "ST-T wave abnormality",
    "LVH": "Left ventricular hypertrophy",
}
EXERCISE_ANGINA = {"N": "No", "Y": "Yes"}
ST_SLOPE = {"Up": "Upsloping", "Flat": "Flat", "Down": "Downsloping"}

st.title("❤️ Heart Disease Risk Predictor")
st.caption("A machine learning demo built on the Heart Failure Prediction dataset. "
           "It is **not** a medical device and does not give a diagnosis.")

tab_predict, tab_about = st.tabs(["Predict", "About the model"])

# ------------------------------------------------------------------ Predict
with tab_predict:
    with st.form("patient_form"):
        st.subheader("Patient details")
        c1, c2 = st.columns(2)

        with c1:
            age = st.slider("Age (years)", 18, 100, 50)
            sex = st.selectbox("Sex", list(SEX), format_func=SEX.get)
            chest_pain = st.selectbox("Chest pain type", list(CHEST_PAIN), format_func=CHEST_PAIN.get)
            resting_bp = st.number_input("Resting blood pressure (mm Hg)", 70, 250, 120)
            chol_unknown = st.checkbox("I don't know the cholesterol value")
            cholesterol = st.number_input("Serum cholesterol (mg/dl)", 80, 700, 200,
                                          disabled=chol_unknown)
            fasting_bs = st.checkbox("Fasting blood sugar > 120 mg/dl")

        with c2:
            resting_ecg = st.selectbox("Resting ECG", list(RESTING_ECG), format_func=RESTING_ECG.get)
            max_hr = st.slider("Maximum heart rate achieved (bpm)", 60, 220, 150)
            exercise_angina = st.selectbox("Exercise-induced angina", list(EXERCISE_ANGINA),
                                           format_func=EXERCISE_ANGINA.get)
            oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.5, 0.0, step=0.1)
            st_slope = st.selectbox("ST slope", list(ST_SLOPE), format_func=ST_SLOPE.get)

        submitted = st.form_submit_button("Predict risk", type="primary", use_container_width=True)

    if submitted:
        patient = pd.DataFrame([{
            "Age": age,
            "Sex": sex,
            "ChestPainType": chest_pain,
            "RestingBP": resting_bp,
            "Cholesterol": np.nan if chol_unknown else cholesterol,
            "FastingBS": int(fasting_bs),
            "RestingECG": resting_ecg,
            "MaxHR": max_hr,
            "ExerciseAngina": exercise_angina,
            "Oldpeak": oldpeak,
            "ST_Slope": st_slope,
        }])

        probability = float(model.predict_proba(patient)[0, 1])
        threshold = info["threshold"]

        st.divider()
        st.subheader("Result")
        m1, m2 = st.columns(2)
        m1.metric("Predicted probability of heart disease", f"{probability:.0%}")
        m2.metric("Decision threshold", f"{threshold:.0%}")
        st.progress(min(max(probability, 0.0), 1.0))

        if probability >= threshold:
            st.error("**Higher risk.** The model flags this profile as likely to have heart disease. "
                     "Please consult a doctor for proper tests.")
        else:
            st.success("**Lower risk.** The model does not flag this profile. "
                       "This does not rule out heart disease; see a doctor if you have symptoms.")

        if chol_unknown:
            st.info("Cholesterol was unknown, so the model estimated it from similar patients.")

        with st.expander("Values sent to the model"):
            st.dataframe(patient, hide_index=True)

# ------------------------------------------------------------------ About
with tab_about:
    st.subheader("Model")
    st.write(f"**Algorithm:** {info['model_name']}")
    st.write(f"**Trained on:** {info['n_rows']} patient records")
    st.write(f"**Cross-validated ROC-AUC:** {info['cv_roc_auc']:.3f}")

    st.subheader("Performance on the held-out test set")
    metrics = pd.DataFrame({
        "Metric": [k.replace("_", " ").title() for k in info["test_metrics"]],
        "Score": [round(v, 3) for v in info["test_metrics"].values()],
    })
    st.dataframe(metrics, hide_index=True)
    st.caption(f"The app flags a patient when the probability is at least {info['threshold']:.0%}. "
               f"That threshold was chosen to reach about {info['target_recall']:.0%} recall in "
               "cross-validation, because missing a sick patient is worse than a false alarm.")

    st.subheader("Which inputs matter most?")
    importance = pd.Series(info["feature_importance"]).sort_values()
    st.bar_chart(importance, horizontal=True)
    st.caption("Permutation importance: how much the test ROC-AUC drops when a feature is shuffled.")

    st.subheader("Limitations")
    st.markdown(
        "- Small dataset (a few hundred to about a thousand patients), so results can vary.\n"
        "- Data comes from a limited set of hospitals and may not represent every population.\n"
        "- The model finds statistical patterns, not causes.\n"
        "- For learning and demonstration only. Never use it to make medical decisions."
    )
