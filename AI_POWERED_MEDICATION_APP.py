import joblib
import numpy as np
import pandas as pd
import streamlit as st

CONDITIONS = ["Diabetes", "Hypertension", "Asthma", "Heart Disease", "Arthritis"]

st.set_page_config(page_title="Medication Adherence System", page_icon="💊")


@st.cache_resource
def load_model():
    # Saved by the notebook (Step 7)
    return joblib.load("medication_model.joblib")


bundle = load_model()
model, scaler, features = bundle["model"], bundle["scaler"], bundle["features"]


def make_rows(df_raw):
    """Turn plain patient columns into the exact columns the model was trained on."""
    X = pd.get_dummies(df_raw, columns=["condition"])
    X = X.reindex(columns=features, fill_value=0)   # add any missing condition columns as 0
    return X


def predict_probability(df_raw):
    X = make_rows(df_raw)
    if scaler is not None:          # Logistic Regression needs scaled numbers
        X = scaler.transform(X)
    return model.predict_proba(X)[:, 1]


def risk_level(p):
    if p < 0.33:
        return "Low"
    elif p < 0.66:
        return "Medium"
    return "High"


MESSAGES = {
    "Low": "Great job! Keep taking your medicine on time. One daily reminder is enough.",
    "Medium": "You may miss some doses. We will send you an extra reminder each day.",
    "High": "You are at high risk of missing doses. We will send frequent reminders "
            "and let your care team know so they can follow up.",
}
COLORS = {"Low": "green", "Medium": "orange", "High": "red"}

FAQ = {
    "What if I miss a dose?": "Take it as soon as you remember, unless it is almost time for the next one. "
                              "Do not take a double dose. Ask your doctor or pharmacist if unsure.",
    "What are common side effects?": "This depends on the medicine. Read the leaflet and tell your doctor "
                                     "about any side effect that worries you.",
    "Can I stop when I feel better?": "No. Do not stop a medicine on your own. Talk to your doctor first.",
}

st.title("💊 Medication Adherence System")
st.caption("Prototype built on simulated data. It gives general guidance only. "
           "Final decisions stay with your doctor.")

view = st.sidebar.radio("View", ["Patient view", "Provider dashboard"])

# ------------------------------------------------------------------ Patient view
if view == "Patient view":
    st.header("Patient view")

    st.subheader("1. Check my risk")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18, 90, 55)
    condition = c2.selectbox("Condition", CONDITIONS)
    doses_per_day = c1.selectbox("Doses per day", [1, 2, 3])
    appts = c2.number_input("Appointments booked (last 6 months)", 1, 6, 3)
    missed_doses = c1.number_input("Doses missed in the last 30 days", 0, int(doses_per_day) * 30, 5)
    missed_appts = c2.number_input("Appointments missed", 0, int(appts), 0)

    if st.button("Check my risk", type="primary"):
        row = pd.DataFrame([{
            "age": age, "condition": condition, "doses_per_day": doses_per_day,
            "missed_doses_last_30d": missed_doses,
            "appointments_scheduled": appts, "missed_appointments": missed_appts,
        }])
        p = float(predict_probability(row)[0])
        level = risk_level(p)
        st.markdown(f"### Risk level: :{COLORS[level]}[{level}]")
        st.write(f"Chance of missing doses in the next 30 days: **{p:.0%}**")
        st.info(MESSAGES[level])

    st.subheader("2. Confirm today's dose")
    if "taken" not in st.session_state:
        st.session_state.taken = 0
    if st.button("I took my medicine"):
        st.session_state.taken += 1
    st.write(f"Doses confirmed in this session: **{st.session_state.taken}**")

    st.subheader("3. Common questions")
    for q, a in FAQ.items():
        with st.expander(q):
            st.write(a)

# ------------------------------------------------------------------ Provider dashboard
else:
    st.header("Provider dashboard")
    st.caption("40 simulated patients (not real people).")

    # Same simulation logic as the notebook, so the mix of patients looks realistic
    rng = np.random.default_rng(7)
    n = 40
    age_s = rng.integers(18, 90, n)
    doses = rng.choice([1, 2, 3], n, p=[0.45, 0.40, 0.15])
    appts_s = rng.integers(1, 7, n)
    forget = np.clip(0.05 + 0.002 * (age_s - 18) + 0.04 * (doses - 1) + rng.normal(0, 0.06, n), 0.01, 0.8)
    sim = pd.DataFrame({
        "patient": [f"P{i+1:02d}" for i in range(n)],
        "age": age_s,
        "condition": rng.choice(CONDITIONS, n),
        "doses_per_day": doses,
        "missed_doses_last_30d": rng.binomial(doses * 30, forget),
        "appointments_scheduled": appts_s,
        "missed_appointments": rng.binomial(appts_s, np.clip(forget * 1.2, 0, 0.9)),
    })
    sim["risk_probability"] = predict_probability(sim.drop(columns="patient"))
    sim["risk_level"] = sim["risk_probability"].apply(risk_level)

    counts = sim["risk_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    m1, m2, m3 = st.columns(3)
    m1.metric("Low risk", int(counts["Low"]))
    m2.metric("Medium risk", int(counts["Medium"]))
    m3.metric("High risk", int(counts["High"]))
    st.bar_chart(counts)

    st.subheader("High-risk patients (follow up first)")
    high = sim[sim["risk_level"] == "High"].sort_values("risk_probability", ascending=False)
    st.dataframe(
        high[["patient", "age", "condition", "missed_doses_last_30d", "missed_appointments", "risk_probability"]]
        .style.format({"risk_probability": "{:.0%}"}),
        hide_index=True,
    )
