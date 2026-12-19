import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(
    page_title="Credit Wise Loan System",
    page_icon="💳",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "artifacts" / "credit_wise_loan.pkl"

@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)

st.title("💳 Credit Wise Loan System")
st.write(
    "Enter applicant details to estimate whether the loan application "
    "will be approved by the trained machine-learning model."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Run the model-serialization cell in "
        "credit_wise.ipynb and place credit_wise_loan.pkl inside the "
        "'artifacts' folder."
    )
    st.stop()

try:
    artifacts = load_artifacts()
except Exception as error:
    st.error(f"Could not load the model artifacts: {error}")
    st.stop()

employment_options = ["Contract", "Salaried", "Self-employed", "Unemployed"]
marital_options = ["Married", "Single"]
purpose_options = ["Business", "Car", "Education", "Home", "Personal"]
property_options = ["Rural", "Semiurban", "Urban"]
education_options = ["Graduate", "Not Graduate"]
gender_options = ["Female", "Male"]
employer_options = ["Business", "Government", "MNC", "Private", "Unemployed"]

with st.form("loan_application_form"):
    st.subheader("Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        applicant_income = st.number_input("Applicant Income", min_value=0.0, value=50000.0, step=1000.0)
        coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=0.0, step=1000.0)
        age = st.number_input("Age", min_value=18.0, max_value=100.0, value=30.0, step=1.0)
        dependents = st.number_input("Dependents", min_value=0.0, value=0.0, step=1.0)
        credit_score = st.number_input("Credit Score", min_value=0.0, max_value=1000.0, value=650.0, step=1.0)
        existing_loans = st.number_input("Existing Loans", min_value=0.0, value=0.0, step=1.0)

    with col2:
        dti_ratio = st.number_input("DTI Ratio", min_value=0.0, value=0.30, step=0.01, format="%.3f")
        savings = st.number_input("Savings", min_value=0.0, value=10000.0, step=500.0)
        collateral_value = st.number_input("Collateral Value", min_value=0.0, value=0.0, step=1000.0)
        loan_amount = st.number_input("Loan Amount", min_value=0.0, value=20000.0, step=1000.0)
        loan_term = st.number_input("Loan Term", min_value=0.0, value=12.0, step=1.0)

    st.subheader("Applicant Category Details")
    col3, col4 = st.columns(2)

    with col3:
        employment_status = st.selectbox("Employment Status", employment_options)
        marital_status = st.selectbox("Marital Status", marital_options)
        loan_purpose = st.selectbox("Loan Purpose", purpose_options)
        property_area = st.selectbox("Property Area", property_options)

    with col4:
        education_level = st.selectbox("Education Level", education_options)
        gender = st.selectbox("Gender", gender_options)
        employer_category = st.selectbox("Employer Category", employer_options)

    submitted = st.form_submit_button("Predict Loan Approval", use_container_width=True)

if submitted:
    # Applicant_ID and Loan_Approved are included as placeholders because
    # the notebook's fitted imputers were trained using the original columns.
    input_data = {
        "Applicant_ID": 0.0,
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Employment_Status": employment_status,
        "Age": age,
        "Marital_Status": marital_status,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Education_Level": education_level,
        "Gender": gender,
        "Employer_Category": employer_category,
        "Loan_Approved": "No"
    }

    try:
        row = pd.DataFrame([input_data])

        # Apply the same fitted imputers used in the notebook.
        row[artifacts["numerical_cols"]] = artifacts["num_imp"].transform(
            row[artifacts["numerical_cols"]]
        )
        row[artifacts["categorical_cols"]] = artifacts["cat_imp"].transform(
            row[artifacts["categorical_cols"]]
        )

        # Match the notebook's LabelEncoder mapping for Education_Level.
        row["Education_Level"] = artifacts["education_encoder"].transform(
            row["Education_Level"].astype(str)
        )

        # Apply the fitted OneHotEncoder.
        ohe_cols = artifacts["ohe_cols"]
        encoded = artifacts["ohe"].transform(row[ohe_cols])
        encoded_df = pd.DataFrame(
            encoded,
            columns=artifacts["ohe"].get_feature_names_out(ohe_cols),
            index=row.index
        )

        processed = pd.concat(
            [row.drop(columns=ohe_cols), encoded_df],
            axis=1
        )

        # Reproduce the notebook's feature engineering and feature removal.
        processed = processed.drop(columns=["Applicant_ID", "Loan_Approved"])
        processed["DTI_Ratio_sq"] = processed["DTI_Ratio"] ** 2
        processed["Credit_Score_sq"] = processed["Credit_Score"] ** 2
        processed = processed.drop(columns=["Credit_Score", "DTI_Ratio"])

        # Preserve the exact feature order used during model training.
        processed = processed.reindex(columns=artifacts["feature_columns"], fill_value=0)

        scaled_input = artifacts["scaler"].transform(processed)
        prediction = artifacts["model"].predict(scaled_input)[0]

        st.subheader("Prediction Result")
        if int(prediction) == 1:
            st.success("The model predicts: Loan Approved")
        else:
            st.warning("The model predicts: Loan Not Approved")

        if hasattr(artifacts["model"], "predict_proba"):
            probability = artifacts["model"].predict_proba(scaled_input)[0]
            st.write(f"Predicted class probability: **{max(probability) * 100:.2f}%**")

        st.caption(
            "This is a machine-learning prediction for educational purposes, "
            "not an actual lending decision or financial recommendation."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.info(
            "Check that the notebook was run from beginning to end and that "
            "the .pkl file was generated using the supplied serialization cell."
        )
