
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Wise Loan System",
    page_icon="💳",
    layout="centered"
)

# ==========================================
# LOAD PKL MODEL
# ==========================================

MODEL_PATH = Path(__file__).parent / "credit_wise_loan.pkl"

@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)

if not MODEL_PATH.exists():
    st.error("Model file not found: credit_wise_loan.pkl")
    st.stop()

try:
    artifacts = load_artifacts()

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

model = artifacts["model"]
scaler = artifacts["scaler"]
num_imp = artifacts["num_imp"]
cat_imp = artifacts["cat_imp"]
ohe = artifacts["ohe"]
feature_columns = artifacts["feature_columns"]

# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("💳 Credit Wise Loan System")

st.write(
    "A Machine Learning-based application "
    "that predicts whether a loan application "
    "is likely to be approved or rejected."
)

st.divider()

# ==========================================
# INPUT FORM
# ==========================================

st.subheader("Applicant Information")

with st.form("loan_form"):

    col1, col2 = st.columns(2)

    with col1:

        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0.0,
            value=50000.0
        )

        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0.0,
            value=0.0
        )

        age = st.number_input(
            "Age",
            min_value=18.0,
            max_value=100.0,
            value=30.0
        )

        dependents = st.number_input(
            "Dependents",
            min_value=0.0,
            value=0.0
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=0.0,
            value=650.0
        )

        existing_loans = st.number_input(
            "Existing Loans",
            min_value=0.0,
            value=0.0
        )

    with col2:

        dti_ratio = st.number_input(
            "DTI Ratio",
            min_value=0.0,
            value=0.30,
            format="%.3f"
        )

        savings = st.number_input(
            "Savings",
            min_value=0.0,
            value=10000.0
        )

        collateral_value = st.number_input(
            "Collateral Value",
            min_value=0.0,
            value=0.0
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0.0,
            value=20000.0
        )

        loan_term = st.number_input(
            "Loan Term",
            min_value=0.0,
            value=12.0
        )

    st.divider()

    st.subheader("Additional Details")

    col3, col4 = st.columns(2)

    with col3:

        employment_status = st.selectbox(
            "Employment Status",
            ["Contract", "Salaried", "Self-employed", "Unemployed"]
        )

        marital_status = st.selectbox(
            "Marital Status",
            ["Married", "Single"]
        )

        loan_purpose = st.selectbox(
            "Loan Purpose",
            ["Business", "Car", "Education", "Home", "Personal"]
        )

        property_area = st.selectbox(
            "Property Area",
            ["Rural", "Semiurban", "Urban"]
        )

    with col4:

        education_level = st.selectbox(
            "Education Level",
            ["Graduate", "Not Graduate"]
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        employer_category = st.selectbox(
            "Employer Category",
            ["Business", "Government", "MNC", "Private", "Unemployed"]
        )

    submitted = st.form_submit_button(
        "Predict Loan Approval",
        use_container_width=True
    )

# ==========================================
# PREDICTION
# ==========================================

if submitted:

    try:

        # Original input columns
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

        input_df = pd.DataFrame([input_data])

        # ==================================
        # MISSING VALUE IMPUTATION
        # ==================================

        numerical_cols = [
            "Applicant_ID",
            "Applicant_Income",
            "Coapplicant_Income",
            "Age",
            "Dependents",
            "Credit_Score",
            "Existing_Loans",
            "DTI_Ratio",
            "Savings",
            "Collateral_Value",
            "Loan_Amount",
            "Loan_Term"
        ]

        categorical_cols = [
            "Employment_Status",
            "Marital_Status",
            "Loan_Purpose",
            "Property_Area",
            "Education_Level",
            "Gender",
            "Employer_Category",
            "Loan_Approved"
        ]

        input_df[numerical_cols] = num_imp.transform(
            input_df[numerical_cols]
        )

        input_df[categorical_cols] = cat_imp.transform(
            input_df[categorical_cols]
        )

        # ==================================
        # LABEL ENCODING
        # ==================================

        input_df["Education_Level"] = input_df[
            "Education_Level"
        ].map({
            "Graduate": 0,
            "Not Graduate": 1
        })

        # ==================================
        # ONE HOT ENCODING
        # ==================================

        ohe_cols = [
            "Employment_Status",
            "Marital_Status",
            "Loan_Purpose",
            "Property_Area",
            "Gender",
            "Employer_Category"
        ]

        encoded = ohe.transform(input_df[ohe_cols])

        encoded_df = pd.DataFrame(
            encoded,
            columns=ohe.get_feature_names_out(ohe_cols),
            index=input_df.index
        )

        input_df = pd.concat(
            [
                input_df.drop(columns=ohe_cols),
                encoded_df
            ],
            axis=1
        )

        # ==================================
        # FEATURE ENGINEERING
        # ==================================

        input_df = input_df.drop(
            columns=["Applicant_ID", "Loan_Approved"]
        )

        input_df["DTI_Ratio_sq"] = (
            input_df["DTI_Ratio"] ** 2
        )

        input_df["Credit_Score_sq"] = (
            input_df["Credit_Score"] ** 2
        )

        input_df = input_df.drop(
            columns=["Credit_Score", "DTI_Ratio"]
        )

        # ==================================
        # FEATURE ORDER
        # ==================================

        input_df = input_df.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # ==================================
        # SCALING
        # ==================================

        scaled_input = scaler.transform(input_df)

        # ==================================
        # MODEL PREDICTION
        # ==================================

        prediction = model.predict(scaled_input)[0]

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:

            st.success(
                "✅ Loan Approved!"
            )

        else:

            st.error(
                "❌ Loan Not Approved!"
            )

        # Prediction probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                scaled_input
            )[0]

            st.write(
                f"Prediction confidence: "
                f"**{max(probabilities) * 100:.2f}%**"
            )

        st.caption(
            "This prediction is generated by a machine learning "
            "model for educational purposes only. "
            "It is not an actual financial lending decision."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")