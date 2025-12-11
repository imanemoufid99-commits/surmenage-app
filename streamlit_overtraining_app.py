import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("rf_overtraining_model.joblib")

st.title("Estimation du Surmenage – Modèle IA")

st.write("Remplis les critères ci-dessous :")

Duration = st.number_input("Durée (min)", 30, 180, 60)
RPE = st.number_input("RPE (1-10)", 1, 10, 5)
HR = st.number_input("Intensité Cardiaque (HR)", 40, 200, 130)
Sleep = st.number_input("Sommeil (heures)", 3.0, 12.0, 7.0)
Fatigue = st.number_input("Fatigue (1-10)", 1, 10, 4)
Pain = st.number_input("Douleur (1-10)", 1, 10, 3)
Stress = st.number_input("Stress (1-10)", 1, 10, 4)

Load = Duration * RPE

ACWR = st.number_input("ACWR (0.5 - 2.0)", 0.5, 2.0, 1.0)
Monotony = st.number_input("Monotonie (0-3)", 0.0, 3.0, 1.0)
WeeklyStrain = st.number_input("Weekly Strain", 0, 6000, 2000)

if st.button("Prédire le surmenage"):
    X = pd.DataFrame([[
        Duration, RPE, HR, Sleep, Fatigue, Pain, Stress,
        Load, ACWR, Monotony, WeeklyStrain
    ]], columns=[
        "Duration_min","RPE","HR_intensity","Sleep_h","Fatigue","Pain","Stress",
        "Load","ACWR","Monotony","WeeklyStrain"
    ])

    pred = model.predict(X)[0]

    if pred == 1:
        st.error("⚠ Risque de surmenage élevé !")
    else:
        st.success("✓ Charge d'entraînement normale.")
