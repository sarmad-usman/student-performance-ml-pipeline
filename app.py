# Streamlit app for the student pass/fail model
# Run it in a terminal with:  streamlit run app.py
# (student_pass_pipeline.joblib and student_learning.csv must be in the same folder)

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.title("Student Pass/Fail Predictor")
st.write("Demo with synthetic data. It must not be used to judge or penalize real students.")

# load the saved pipeline (preprocessing + model) and the dataset (for the comparison graph)
model = joblib.load("student_pass_pipeline.joblib")
data = pd.read_csv("student_learning.csv")

# input form
hours_studied = st.slider("Hours studied", 0.0, 12.0, 5.0, 0.1)
attendance = st.slider("Attendance (%)", 0, 100, 75)
practice_tests = st.number_input("Practice tests taken", 0, 20, 3)
sleep_hours = st.slider("Sleep hours", 3.0, 12.0, 6.5, 0.1)
study_method = st.selectbox("Study method", ["self", "group", "video"])

if st.button("Predict"):
    # same column names as in training
    row = pd.DataFrame([{
        "hours_studied": hours_studied,
        "attendance": attendance,
        "practice_tests": practice_tests,
        "sleep_hours": sleep_hours,
        "study_method": study_method,
    }])

    pred = model.predict(row)[0]
    prob = model.predict_proba(row)[0][1]

    if pred == 1:
        st.success("Predicted class: PASS (1)")
    else:
        st.error("Predicted class: FAIL (0)")
    st.write("Probability of passing:", round(float(prob), 2))

    # Graph 1: predicted probability
    fig1, ax1 = plt.subplots(figsize=(5, 3))
    ax1.bar(["Fail", "Pass"], [1 - prob, prob], color=["tomato", "seagreen"])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("probability")
    ax1.set_title("Predicted probability")
    for i, v in enumerate([1 - prob, prob]):
        ax1.text(i, v + 0.02, str(round(float(v), 2)), ha="center")
    st.pyplot(fig1)

    # Graph 2: this student compared with the average passed / failed student
    cols = ["hours_studied", "attendance", "practice_tests", "sleep_hours"]
    avg_pass = data[data["passed"] == 1][cols].mean()
    avg_fail = data[data["passed"] == 0][cols].mean()
    mine = row[cols].iloc[0]

    fig2, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, col in zip(axes, cols):
        ax.bar(["You", "Avg pass", "Avg fail"],
               [mine[col], avg_pass[col], avg_fail[col]],
               color=["steelblue", "seagreen", "tomato"])
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=30)
    fig2.tight_layout()
    st.pyplot(fig2)

st.caption("Limitations: only 280 synthetic students and 5 features. The prediction can be wrong, so a person should always review it.")