import csv
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC

PREPROCESSOR_PATH = Path("preprocessing_pipeline.joblib")
FINAL_MODEL_PATH = Path("FINAL_MODEL.joblib")
SVM_MODEL_PATH = Path("svm_model.joblib")
TRAIN_FEATURES_PATH = Path("X_train_cleaned.csv")
TRAIN_LABELS_PATH = Path("y_train.csv")

NUMERICAL_COLS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
    "Trans_Amt_per_Ct",
    "Activity_Ratio",
]
BINARY_COLS = ["Gender"]
ORDINAL_COLS = ["Education_Level", "Income_Category", "Card_Category"]
ONEHOT_COLS = ["Marital_Status"]

EDUCATION_ORDER = [
    "Unknown",
    "Uneducated",
    "High School",
    "College",
    "Graduate",
    "Post-Graduate",
    "Doctorate",
]
INCOME_ORDER = [
    "Unknown",
    "Less than $40K",
    "$40K - $60K",
    "$60K - $80K",
    "$80K - $120K",
    "$120K +",
]
CARD_ORDER = ["Blue", "Silver", "Gold", "Platinum"]

TARGET_LABELS = {0: "Existing Customer", 1: "Attrited Customer"}
PCA_COMPONENTS = 13

RAW_INPUT_ORDER = [
    "Customer_Age",
    "Gender",
    "Dependent_count",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]

CSV_INPUT_HELP = (
    "Paste a single comma-separated row with the raw customer fields in this order:\n"
    f"{', '.join(RAW_INPUT_ORDER)}\n"
    "You can also include the derived fields `Trans_Amt_per_Ct` and `Activity_Ratio` at the end, and they will be ignored."
)

INTEGER_SCALAR_COLS = {
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Total_Trans_Ct",
}


class OutlierWinsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor
        self.bounds_ = {}

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.columns_ = X.columns.tolist()
        else:
            self.columns_ = [f"col_{i}" for i in range(X.shape[1])]
        X_df = pd.DataFrame(X, columns=self.columns_) if not isinstance(X, pd.DataFrame) else X
        for col in X_df.columns:
            q1 = X_df[col].quantile(0.25)
            q3 = X_df[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X, columns=self.columns_) if not isinstance(X, pd.DataFrame) else X.copy()
        for col in X_df.columns:
            lo, hi = self.bounds_[col]
            X_df[col] = X_df[col].clip(lower=lo, upper=hi)
        return X_df.values if not isinstance(X, pd.DataFrame) else X_df

    def get_feature_names_out(self, input_features=None):
        return input_features if input_features is not None else self.columns_

    def __sklearn_tags__(self):
        from sklearn.utils._tags import Tags

        return Tags()


class BinaryEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        arr = pd.Series(X).ravel()
        vals = pd.unique(arr)
        self.mapping_ = {vals[0]: 0, vals[1]: 1}
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = X.columns.tolist()
        elif hasattr(X, "name"):
            self.feature_names_ = [X.name]
        else:
            self.feature_names_ = [f"binary_{i}" for i in range(X.shape[1] if X.ndim > 1 else 1)]
        return self

    def transform(self, X):
        arr = np.asarray(X).ravel()
        result = np.zeros(len(arr), dtype=float)
        for k, v in self.mapping_.items():
            result[arr == k] = v
        return result.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return input_features if input_features is not None else self.feature_names_


@st.cache_resource
def build_preprocessing_pipeline():
    numerical_pipeline = Pipeline([
        ("winsorizer", OutlierWinsorizer(factor=1.5)),
        ("scaler", StandardScaler()),
    ])

    binary_pipeline = Pipeline([
        ("binary_enc", BinaryEncoder()),
        ("scaler", StandardScaler()),
    ])

    ordinal_pipeline = Pipeline([
        (
            "ordinal_enc",
            OrdinalEncoder(
                categories=[EDUCATION_ORDER, INCOME_ORDER, CARD_ORDER],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
        ("scaler", StandardScaler()),
    ])

    onehot_pipeline = Pipeline([
        (
            "onehot_enc",
            OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_COLS),
            ("bin", binary_pipeline, BINARY_COLS),
            ("ord", ordinal_pipeline, ORDINAL_COLS),
            ("ohe", onehot_pipeline, ONEHOT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


@st.cache_resource
def load_preprocessor():
    if PREPROCESSOR_PATH.exists():
        try:
            return joblib.load(PREPROCESSOR_PATH)
        except Exception:
            pass
    return build_preprocessing_pipeline()


@st.cache_resource
def load_or_train_model():
    if FINAL_MODEL_PATH.exists():
        return joblib.load(FINAL_MODEL_PATH)

    if SVM_MODEL_PATH.exists():
        return joblib.load(SVM_MODEL_PATH)

    if not TRAIN_FEATURES_PATH.exists() or not TRAIN_LABELS_PATH.exists():
        raise FileNotFoundError(
            "Training artifact missing. Place X_train_cleaned.csv and y_train.csv in the project directory."
        )

    X_train = pd.read_csv(TRAIN_FEATURES_PATH)
    y_train = pd.read_csv(TRAIN_LABELS_PATH).iloc[:, 0]

    model = Pipeline(
        [
            ("pca", PCA(n_components=PCA_COMPONENTS, random_state=42)),
            ("svm", SVC(kernel="rbf", probability=True, gamma="scale", C=1.0, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    joblib.dump(model, FINAL_MODEL_PATH)
    joblib.dump(model, SVM_MODEL_PATH)
    return model


def make_prediction(input_data: dict) -> tuple[int, float]:
    df_input = pd.DataFrame([input_data])

    # Feature engineering (same as notebook)
    df_input['Trans_Amt_per_Ct'] = df_input['Total_Trans_Amt'] / df_input['Total_Trans_Ct'].replace(0, 1)
    df_input['Activity_Ratio'] = df_input['Months_Inactive_12_mon'] / 12.0

    # Drop Avg_Open_To_Buy (multicollinearity)
    df_input = df_input.drop(columns=['Avg_Open_To_Buy'])

    preprocessor = load_preprocessor()
    model = load_or_train_model()
    X_transformed = preprocessor.transform(df_input)
    prediction = model.predict(X_transformed)[0]
    proba = float(model.predict_proba(X_transformed)[0][prediction])
    return int(prediction), proba


def _looks_like_header(row: list[str]) -> bool:
    normalized = [cell.strip().lower() for cell in row if cell.strip()]
    if not normalized:
        return False
    return any(field.lower() in normalized for field in RAW_INPUT_ORDER)


def _coerce_csv_value(col: str, raw_value: str):
    value = raw_value.strip()
    if value == "":
        raise ValueError(f"Missing value for {col}.")
    if col in INTEGER_SCALAR_COLS:
        return int(float(value))
    if col in {
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Avg_Open_To_Buy",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Trans_Amt",
        "Total_Ct_Chng_Q4_Q1",
        "Avg_Utilization_Ratio",
    }:
        return float(value)
    return value


def parse_csv_input(csv_text: str) -> dict:
    reader = csv.reader(io.StringIO(csv_text.strip()))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("No CSV data found.")

    if _looks_like_header(rows[0]):
        rows = rows[1:]
    if not rows:
        raise ValueError("No data rows found after the header.")

    row = rows[0]
    if row and row[0].strip() == "":
        row = row[1:]

    if len(row) == len(RAW_INPUT_ORDER) + 2:
        row = row[: len(RAW_INPUT_ORDER)]

    if len(row) != len(RAW_INPUT_ORDER):
        raise ValueError(
            f"Expected {len(RAW_INPUT_ORDER)} values in the CSV row, got {len(row)}. "
            "Use the raw feature order from the app help text."
        )

    return {col: _coerce_csv_value(col, value) for col, value in zip(RAW_INPUT_ORDER, row)}


def main():
    st.set_page_config(page_title="Attrition SVM Predictor", page_icon=":bar_chart:")
    st.title("Bank Customer Attrition Predictor")
    st.markdown(
        "Use the trained SVM model to predict whether a customer is likely to attrite based on their profile."
    )

    input_method = st.radio(
        "Input method",
        ["Manual entry", "Paste CSV row"],
        index=0,
    )

    csv_text = ""
    uploaded_file = None

    with st.form(key="prediction_form"):
        st.subheader("Customer Profile")

        if input_method == "Manual entry":
            col1, col2 = st.columns(2)

            with col1:
                customer_age = st.number_input("Customer Age", min_value=18, max_value=100, value=45)
                dependent_count = st.number_input("Dependent count", min_value=0, max_value=10, value=1)
                months_on_book = st.number_input("Months on book", min_value=0, max_value=120, value=35)
                total_relationship_count = st.number_input(
                    "Total relationship count", min_value=0, max_value=15, value=5
                )
                months_inactive = st.number_input(
                    "Months inactive in last 12 months", min_value=0, max_value=12, value=2
                )
                contacts_count = st.number_input(
                    "Contacts count in last 12 months", min_value=0, max_value=50, value=2
                )
                credit_limit = st.number_input(
                    "Credit limit", min_value=0.0, max_value=500000.0, value=10000.0, step=100.0)
                total_revolving_bal = st.number_input(
                    "Total revolving balance", min_value=0.0, max_value=100000.0, value=2000.0, step=50.0)

            with col2:
                avg_open_to_buy = st.number_input(
                    "Avg open to buy", min_value=0.0, max_value=500000.0, value=8000.0, step=100.0
                )
                total_amt_chng_q4_q1 = st.number_input(
                    "Total amount change Q4/Q1", min_value=0.0, max_value=10.0, value=1.2, step=0.01
                )
                total_trans_amt = st.number_input(
                    "Total transaction amount", min_value=0.0, max_value=100000.0, value=5000.0, step=50.0
                )
                total_trans_ct = st.number_input(
                    "Total transaction count", min_value=0, max_value=500, value=50
                )
                total_ct_chng_q4_q1 = st.number_input(
                    "Total count change Q4/Q1", min_value=0.0, max_value=10.0, value=0.8, step=0.01
                )
                avg_utilization_ratio = st.number_input(
                    "Avg utilization ratio", min_value=0.0, max_value=1.0, value=0.35, step=0.01
                )
                gender = st.selectbox("Gender", ["F", "M"])
                education_level = st.selectbox("Education Level", EDUCATION_ORDER)
                income_category = st.selectbox("Income Category", INCOME_ORDER)
                card_category = st.selectbox("Card Category", CARD_ORDER)
                marital_status = st.selectbox(
                    "Marital Status", ["Married", "Single", "Divorced", "Unknown"]
                )
        else:
            uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
            csv_text = st.text_area("Paste comma-separated row", value="", help=CSV_INPUT_HELP, height=200)
            st.markdown(
                "**Expected raw feature order:** "
                f"{', '.join(RAW_INPUT_ORDER)}"
            )
            st.markdown(
                "You may also paste a row that includes `Trans_Amt_per_Ct` and `Activity_Ratio` as the final columns; they will be ignored."
            )

        submit_button = st.form_submit_button("Predict Attrition")

    if submit_button:
        try:
            if input_method == "Manual entry":
                input_data = {
                    "Customer_Age": customer_age,
                    "Dependent_count": dependent_count,
                    "Months_on_book": months_on_book,
                    "Total_Relationship_Count": total_relationship_count,
                    "Months_Inactive_12_mon": months_inactive,
                    "Contacts_Count_12_mon": contacts_count,
                    "Credit_Limit": credit_limit,
                    "Total_Revolving_Bal": total_revolving_bal,
                    "Avg_Open_To_Buy": avg_open_to_buy,
                    "Total_Amt_Chng_Q4_Q1": total_amt_chng_q4_q1,
                    "Total_Trans_Amt": total_trans_amt,
                    "Total_Trans_Ct": total_trans_ct,
                    "Total_Ct_Chng_Q4_Q1": total_ct_chng_q4_q1,
                    "Avg_Utilization_Ratio": avg_utilization_ratio,
                    "Gender": gender,
                    "Education_Level": education_level,
                    "Income_Category": income_category,
                    "Card_Category": card_category,
                    "Marital_Status": marital_status,
                }
            else:
                if uploaded_file is not None and not csv_text.strip():
                    file_text = uploaded_file.getvalue().decode("utf-8")
                    csv_text = file_text
                input_data = parse_csv_input(csv_text)

            prediction, probability = make_prediction(input_data)
            st.success(f"Prediction: {TARGET_LABELS[prediction]}")
            st.info(f"Model confidence: {probability * 100:.1f}%")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.markdown("---")
    st.write("### Notes")
    st.write(
        "The app uses the same preprocessing scheme as the original notebook and a trained SVM classifier. "
        "It automatically creates engineered features (Trans_Amt_per_Ct, Activity_Ratio) and loads the model from "
        "`FINAL_MODEL.joblib` or `svm_model.joblib`. If neither exists, it trains a new model."
    )


if __name__ == "__main__":
    main()
