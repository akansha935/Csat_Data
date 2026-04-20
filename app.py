import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ===============================
# LOAD FILES
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

xgb = joblib.load(os.path.join(BASE_DIR, "xgb_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(BASE_DIR, "encoders.pkl"))
feature_columns = joblib.load(os.path.join(BASE_DIR, "feature_columns.pkl"))

try:
    tfidf = joblib.load(os.path.join(BASE_DIR, "tfidf.pkl"))
except:
    tfidf = None

# ===============================
# UI
# ===============================
st.set_page_config(page_title="CSAT Prediction", layout="centered")

st.title("📊 CSAT Score Prediction")
st.write("Predict customer satisfaction score using ML model")

# ===============================
# INPUTS (simple & safe)
# ===============================
response_time = st.number_input("Response Time (seconds)", 0.0)
order_to_issue_time = st.number_input("Order to Issue Time (seconds)", 0.0)
hour_reported = st.slider("Hour Reported", 0, 23, 12)
day_of_week = st.slider("Day of Week (0=Mon)", 0, 6, 2)

remarks = st.text_area("Customer Remarks (optional)")

# ===============================
# PREPROCESS
# ===============================
def preprocess():
    data = {
        "response_time": response_time,
        "order_to_issue_time": order_to_issue_time,
        "hour_reported": hour_reported,
        "day_of_week": day_of_week
    }

    df = pd.DataFrame([data])

    # Apply encoders safely
    for col, le in encoders.items():
        if col in df.columns:
            try:
                df[col] = le.transform(df[col].astype(str))
            except:
                df[col] = 0

    # TF-IDF
    if tfidf is not None:
        text = [remarks if remarks else ""]
        text_features = tfidf.transform(text).toarray()

        text_df = pd.DataFrame(
            text_features,
            columns=tfidf.get_feature_names_out()
        )

        df = pd.concat([df.reset_index(drop=True), text_df], axis=1)

    # Align features
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_columns]

    return df

# ===============================
# PREDICTION
# ===============================
if st.button("Predict CSAT"):
    try:
        df_input = preprocess()

        pred = xgb.predict(df_input)[0]
        pred = np.clip(pred, 1, 5)

        st.success(f"🎯 Predicted CSAT Score: {round(pred, 2)}")

        # Rating feedback
        if pred >= 4:
            st.write("😊 Excellent")
        elif pred >= 3:
            st.write("🙂 Good")
        else:
            st.write("😞 Needs Improvement")

    except Exception as e:
        st.error(f"Error: {e}")
