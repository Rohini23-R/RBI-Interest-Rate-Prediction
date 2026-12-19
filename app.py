import streamlit as st
import pandas as pd
import joblib

# =====================================
# PAGE SETTINGS
# =====================================

st.set_page_config(
    page_title="RBI Interest Rate Prediction",
    page_icon="📊",
    layout="wide"
)

# =====================================
# LOAD MODEL, FEATURES AND DATASET
# =====================================

@st.cache_resource
def load_model():
    model = joblib.load("final_rbi_model.pkl")
    features = joblib.load("model_features.pkl")
    return model, features

@st.cache_data
def load_data():
    data = pd.read_csv("cleaned_rbi_data.csv")
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)
    return data

try:
    model, features = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()


# =====================================
# TITLE
# =====================================

st.title("📊 RBI Interest Rate Prediction System")

st.subheader("Using Python and Machine Learning")

st.write(
    "This application analyzes historical RBI interest "
    "rate data and predicts the next MCLR observation."
)


# =====================================
# DATASET OVERVIEW
# =====================================

st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Records",
    len(df)
)

col2.metric(
    "Average MCLR",
    f"{df['MCLR_Average'].mean():.3f}%"
)

latest_mclr = df["MCLR_Average"].iloc[-1]

col3.metric(
    "Latest MCLR",
    f"{latest_mclr:.3f}%"
)


# =====================================
# HISTORICAL TREND
# =====================================

st.header("Historical MCLR Trend")

st.line_chart(
    df.set_index("date")["MCLR_Average"]
)


# =====================================
# HISTORICAL DATASET
# =====================================

st.header("Historical Dataset")

st.dataframe(
    df,
    use_container_width=True
)


# =====================================
# MACHINE LEARNING PREDICTION
# =====================================

st.header("🔮 MCLR Prediction")

# Source-column aliases for lag features.
aliases = {
    "MCLR_Lag1": [
        "MCLR_Average"
    ],
    "Repo_Lag1": [
        "Policy Repo Rate"
    ],
    "Term_Deposit_Lag1": [
        "Term Deposit Rate >1 Year"
    ]
}

# Prepare input for the saved model.
input_values = {}
missing_features = []

for feature in features:

    # For lag features, use the latest
    # available original observation.
    if feature in aliases:

        source_column = next(
            (
                col for col in aliases[feature]
                if col in df.columns
            ),
            None
        )

        if source_column is not None:
            input_values[feature] = df[source_column].iloc[-2]

        else:
            missing_features.append(feature)

    # For other features, use their
    # latest available values.
    elif feature in df.columns:

        input_values[feature] = df[feature].iloc[-1]

    else:
        missing_features.append(feature)


# Stop if required input columns are unavailable.
if missing_features:

    st.error(
        "Cannot make prediction. Missing required features: "
        + ", ".join(missing_features)
    )

    st.write("Model Features:", features)
    st.write("Available Columns:", df.columns.tolist())

    st.stop()


# Create input DataFrame in model feature order.
latest_input = pd.DataFrame(
    [[input_values[feature] for feature in features]],
    columns=features
)


# =====================================
# MAKE PREDICTION
# =====================================

try:

    predicted_mclr = model.predict(latest_input)[0]

    st.success("Prediction completed successfully!")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Latest Actual MCLR",
            f"{latest_mclr:.3f}%"
        )

    with col2:
        st.metric(
            "Predicted Next MCLR",
            f"{predicted_mclr:.3f}%"
        )

    # Prediction difference
    difference = predicted_mclr - latest_mclr

    st.subheader("Prediction Analysis")

    if difference > 0:
        st.info(
            f"Predicted MCLR may increase by "
            f"{difference:.3f} percentage points."
        )

    elif difference < 0:
        st.info(
            f"Predicted MCLR may decrease by "
            f"{abs(difference):.3f} percentage points."
        )

    else:
        st.info("Predicted MCLR remains unchanged.")

    # Actual vs predicted visualization
    st.subheader("Latest Actual vs Predicted MCLR")

    comparison = pd.DataFrame({
        "Type": [
            "Latest Actual MCLR",
            "Next Predicted MCLR"
        ],
        "Rate": [
            latest_mclr,
            predicted_mclr
        ]
    })

    st.bar_chart(
        comparison.set_index("Type")
    )

    st.caption(
        "The predicted value is a model estimate, "
        "not an official RBI announcement."
    )

except Exception as e:

    st.error(f"Prediction error: {e}")


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "RBI Interest Rate Prediction System | "
    "Python | Streamlit | Machine Learning"
)
# =====================================
# MODEL PERFORMANCE EVALUATION
# =====================================

st.header("📈 Model Performance Evaluation")

evaluation = joblib.load("model_evaluation.pkl")

st.subheader("Model Comparison")

comparison_data = pd.DataFrame(evaluation).T

st.dataframe(
    comparison_data.style.format("{:.4f}"),
    use_container_width=True
)

st.subheader("Linear Regression Performance")

lr_results = evaluation["Linear Regression"]

col1, col2, col3 = st.columns(3)

col1.metric(
    "MAE",
    f"{lr_results['MAE']:.4f}"
)

col2.metric(
    "RMSE",
    f"{lr_results['RMSE']:.4f}"
)

col3.metric(
    "R² Score",
    f"{lr_results['R2 Score']:.4f}"
)

st.caption(
    "Evaluation metrics are calculated using "
    "the chronological 80:20 test split."
)