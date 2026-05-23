# ==========================================
# IMPORT LIBRARIES
# ==========================================
import streamlit as st
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# ==========================================
# STREAMLIT CONFIG
# ==========================================
st.set_page_config(
    page_title="Prostate Cancer Prediction",
    layout="centered"
)

st.title("Prostate Cancer Prediction System")

st.write("""
This application predicts the likelihood of prostate cancer
using a Random Forest Machine Learning model.
""")

# ==========================================
# LOAD DATASET
# ==========================================
df = pd.read_excel("prostate_cancer_dataset_real.xlsx")

# ==========================================
# ENCODERS
# ==========================================
le_dre = LabelEncoder()
le_family = LabelEncoder()
le_hesitancy = LabelEncoder()
le_outcome = LabelEncoder()

df["dre_result"] = le_dre.fit_transform(df["dre_result"])
df["family_history"] = le_family.fit_transform(df["family_history"])
df["urinary_hesitancy"] = le_hesitancy.fit_transform(df["urinary_hesitancy"])
df["outcome"] = le_outcome.fit_transform(df["outcome"])

# ==========================================
# FEATURES & TARGET
# ==========================================
X = df[[
    "age",
    "psa_level",
    "prostate_volume",
    "psa_density",
    "family_history",
    "urinary_hesitancy",
    "dre_result"
]]

y = df["outcome"]

# ==========================================
# TRAIN MODEL
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# ACCURACY
# ==========================================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Performance")
st.write(f"Accuracy: {accuracy * 100:.2f}%")

# ==========================================
# USER INPUT (RE-ORDERED)
# ==========================================
st.subheader("Enter Patient Information")

# 1. AGE
age = st.number_input("Patient Age", 30, 100, 55)

# 2. PSA LEVEL
psa_level = st.number_input("PSA Level", 0.0, 50.0, 5.0, step=0.1)

# 3. PROSTATE VOLUME
prostate_volume = st.number_input("Prostate Volume", 1.0, 200.0, 35.0, step=0.1)

# 4. PSA DENSITY (AUTO CALCULATED)
psa_density = round(psa_level / prostate_volume, 3) if prostate_volume > 0 else 0.0

st.write(f"PSA Density (Auto-calculated): {psa_density:.3f}")

# 5. FAMILY HISTORY
family_history = st.selectbox("Family History", ["No", "Yes"])

# 6. URINARY HESITANCY
urinary_hesitancy = st.selectbox("Urinary Hesitancy", ["No", "Yes"])

# 7. DRE RESULT
dre_result = st.selectbox("DRE Result", ["Normal", "Abnormal"])

# ==========================================
# ENCODING INPUT
# ==========================================
dre_encoded = le_dre.transform([dre_result])[0]
family_encoded = le_family.transform([family_history])[0]
hesitancy_encoded = le_hesitancy.transform([urinary_hesitancy])[0]

# ==========================================
# INPUT DATAFRAME
# ==========================================
input_data = pd.DataFrame({
    "age": [age],
    "psa_level": [psa_level],
    "prostate_volume": [prostate_volume],
    "psa_density": [psa_density],
    "family_history": [family_encoded],
    "urinary_hesitancy": [hesitancy_encoded],
    "dre_result": [dre_encoded]
})

# ==========================================
# PREDICTION
# ==========================================
if st.button("Predict Outcome"):

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)

    result = le_outcome.inverse_transform([prediction])[0]

    st.subheader("Prediction Result")

    if result == "Positive":
        st.error("The patient is likely to have Prostate Cancer.")
    else:
        st.success("The patient is unlikely to have Prostate Cancer.")

    st.subheader("Prediction Probability")

    st.write(f"Negative Probability: {probability[0][0] * 100:.2f}%")
    st.write(f"Positive Probability: {probability[0][1] * 100:.2f}%")

# ==========================================
# FEATURE IMPORTANCE
# ==========================================
st.subheader("Feature Importance")

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

st.dataframe(importance_df)

st.bar_chart(importance_df.set_index("Feature"))