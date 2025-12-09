import streamlit as st 
import pandas as pd
import joblib
import base64
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ------------------ BACKGROUND IMAGE (LOCAL) ------------------
def add_bg_from_local(image_file):
    with open(image_file, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-attachment: fixed;
            background-size: cover;
            background-color: white !important;
        }}

        /* Make all fonts white by default */
        .stMarkdown, .stTabs [role="tab"], .stTextInput label,
        .stSelectbox label, .stNumberInput label, .stTitle, .stHeader {{
            color: white !important;
        }}

        /* Main title font */
        h1 {{ color: white !important; }}

        /* Force table/document text to be black */
        [data-testid="stDataFrame"] table,
        [data-testid="stDataFrame"] table th,
        [data-testid="stDataFrame"] table td {{
            color: black !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ✅ Place "Image.png" in the same folder as app.py
add_bg_from_local("Image.png")

# ------------------ LOAD MODEL & SCALER ------------------
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💓 Heart Disease Prediction App")

# ------------------ TABS ------------------
tab1, tab2 = st.tabs(["📂 Bulk CSV Prediction", "🧍 Single Person Prediction"])

# ------------------ BULK PREDICTION ------------------
with tab1:
    uploaded_file = st.file_uploader(" 📄Upload Test CSV", type=["csv"])

    if uploaded_file is not None:
        # 🔥 Read CSV only once
        test_data = pd.read_csv(uploaded_file)

        # Separate features
        if "target" in test_data.columns:
            features = test_data.drop("target", axis=1)
            y_true = test_data["target"]  # For confusion matrix
        else:
            features = test_data.copy()
            y_true = None

        # Scale features
        features_scaled = scaler.transform(features)

        # Predict
        predictions = model.predict(features_scaled)
        test_data["Prediction"] = predictions

        # ✅ User option to select output type
        view_option = st.radio("Choose what to view:", ["📄 Document (Table/CSV)", "📊 Graph View"])

        if view_option == "📄 Document (Table/CSV)":
            # Row coloring for dataframe
            def color_rows(row):
                return ["background-color: red; color: white" if row["Prediction"] == 1
                        else "background-color: lightgreen; color: black"] * len(row)

            st.write("### Prediction Results")
            st.dataframe(test_data.style.apply(color_rows, axis=1))

            # Download button
            csv_with_predictions = test_data.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Results as CSV",
                data=csv_with_predictions,
                file_name="predictions.csv",
                mime="text/csv"
            )

        elif view_option == "📊 Graph View":
            st.write("### Graphical Insights")

            # 1. Count of predictions
            st.bar_chart(test_data["Prediction"].value_counts())

            # 2. Actual vs Predicted (if target exists)
            if y_true is not None:
                st.write("#### Actual vs Predicted")
                fig, ax = plt.subplots()
                pd.crosstab(y_true, test_data["Prediction"], rownames=["Actual"], colnames=["Predicted"]).plot(kind="bar", ax=ax)
                st.pyplot(fig)

                # 🔥 Confusion Matrix Heatmap
                st.write("#### Confusion Matrix")
                cm = confusion_matrix(y_true, test_data["Prediction"])
                fig, ax = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                            xticklabels=["No Disease", "Disease"],
                            yticklabels=["No Disease", "Disease"],
                            ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

            # 3. Correlation Heatmap
            st.write("#### Correlation Heatmap of Features")
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(features.corr(), annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)

# ------------------ SINGLE PERSON PREDICTION ------------------
with tab2:
    st.write("### Enter Patient Details")

    # Collect inputs
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex (1 = Male, 0 = Female)", [0, 1])
    cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)
    chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)", [0, 1])
    restecg = st.selectbox("Rest ECG (0-2)", [0, 1, 2])
    thalach = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [0, 1])
    oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, max_value=10.0, value=1.0)
    slope = st.selectbox("Slope of Peak Exercise ST (0-2)", [0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia (0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect)", [0, 1, 2])

    if st.button("Predict for This Person"):
        input_data = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
        }])

        # Scale and predict
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

        # Show result
        if prediction == 1:
            st.error("⚠️ High Risk: This person is likely to have Heart Disease.")
        else:
            st.success("✅ Low Risk: This person is unlikely to have Heart Disease.")
