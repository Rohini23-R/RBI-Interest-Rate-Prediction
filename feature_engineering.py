import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

# Load cleaned dataset
df = pd.read_csv("cleaned_rbi_data.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Sort data by date
df = df.sort_values("date")

# Check selected features
print("Available columns:")
print(df.columns.tolist())

print("\nDataset shape:")
print(df.shape)

# Check numerical and non-numerical columns

print("\nColumn Data Types:")
print(df.dtypes)

# Select numerical columns
numeric_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nNumerical Columns:")
print(numeric_columns)

print("\nMissing Values:")
print(df.isnull().sum().sum())


# Inspect string columns

string_columns = df.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nString Column Values:")

for column in string_columns:
    print("\n", column)
    print(df[column].head(10).tolist())
# Create previous observation features

df["MCLR_Lag1"] = df["MCLR_Average"].shift(1)

df["Repo_Lag1"] = df["Policy Repo Rate"].shift(1)

df["Term_Deposit_Lag1"] = df[
    "Term Deposit Rate >1 Year"
].shift(1)

print("\nLag Features:")
print(
    df[[
        "date",
        "MCLR_Average",
        "MCLR_Lag1",
        "Repo_Lag1",
        "Term_Deposit_Lag1"
    ]].head(10)
)

# Create next observation target

df["MCLR_Next"] = df["MCLR_Average"].shift(-1)

print("\nNext Observation Target:")
print(
    df[[
        "date",
        "MCLR_Average",
        "MCLR_Next"
    ]].head(10)
)

print("\nLast 5 Rows:")
print(
    df[[
        "date",
        "MCLR_Average",
        "MCLR_Next"
    ]].tail()
)
# Select input features
features = [
    "Cash Reserve Ratio",
    "Statutory Liquidity Ratio",
    "Policy Repo Rate",
    "Reverse Repo Rate",
    "Bank Rate",
    "Base Rate",
    "Term Deposit Rate >1 Year",
    "Savings Deposit Rate",
    "Call Money Rate (Weighted Average)",
    "91-Day Treasury Bill (Primary) Yield",
    "MCLR_Average",
    "MCLR_Lag1",
    "Repo_Lag1",
    "Term_Deposit_Lag1"
]

# Create ML dataset

ml_df = df[features + ["MCLR_Next"]].copy()

# Remove rows with missing values

ml_df = ml_df.dropna()

print("\nFinal ML Dataset:")
print(ml_df.head())

print("\nFinal Dataset Shape:")
print(ml_df.shape)

print("\nMissing Values:")
print(ml_df.isnull().sum().sum())
# Separate input features and target

X = ml_df[features]
y = ml_df["MCLR_Next"]

# Chronological train-test split (80:20)

split_index = int(len(ml_df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Display results

print("\nTraining and Testing Data")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Linear Regression Model

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nLINEAR REGRESSION RESULTS")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Compare actual and predicted values

results = pd.DataFrame({
    "Actual MCLR": y_test.values,
    "Predicted MCLR": y_pred
})

print("\nActual vs Predicted:")
print(results.head(10))

# Random Forest Regression

from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    max_depth=5
)

# Train model
rf_model.fit(X_train, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test)

# Evaluate model
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)

print("\nRANDOM FOREST RESULTS")

print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)


#------------------------------------------------------------
# -------------------------------
# PERSISTENCE BASELINE
# -------------------------------

# Predict next MCLR using current MCLR
baseline_pred = X_test["MCLR_Average"].values

# Evaluate baseline
baseline_mae = mean_absolute_error(y_test, baseline_pred)

baseline_mse = mean_squared_error(y_test, baseline_pred)

baseline_rmse = np.sqrt(baseline_mse)

baseline_r2 = r2_score(y_test, baseline_pred)

print("\nPERSISTENCE BASELINE RESULTS")

print("MAE:", baseline_mae)
print("MSE:", baseline_mse)
print("RMSE:", baseline_rmse)
print("R2 Score:", baseline_r2)
# =====================================
# SAVE MODEL EVALUATION RESULTS
# =====================================

import joblib

evaluation_results = {
    "Linear Regression": {
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    },
    "Random Forest": {
        "MAE": rf_mae,
        "RMSE": rf_rmse,
        "R2 Score": rf_r2
    },
    "Persistence Baseline": {
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2 Score": baseline_r2
    }
}

joblib.dump(
    evaluation_results,
    "model_evaluation.pkl"
)

print("\nModel evaluation saved successfully!")
#------------------------------------------------------------
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Get dates for testing data
test_dates = df.loc[X_test.index, "date"]

# Plot Actual vs Predicted MCLR
plt.figure(figsize=(12, 6))

plt.plot(
    test_dates,
    y_test.values,
    label="Actual MCLR",
    marker="o"
)

plt.plot(
    test_dates,
    y_pred,
    label="Predicted MCLR",
    marker="x"
)

plt.title("Actual vs Predicted MCLR - Linear Regression")
plt.xlabel("Date")
plt.ylabel("MCLR Value")

plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter("%b %Y")
)

plt.gca().xaxis.set_major_locator(
    mdates.MonthLocator(interval=2)
)

plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()
# =====================================
# CHRONOLOGICAL VALIDATION
# =====================================

tscv = TimeSeriesSplit(n_splits=5)

lr_scores = []
rf_scores = []
baseline_scores = []

for train_index, test_index in tscv.split(X):

    X_train_cv = X.iloc[train_index]
    X_test_cv = X.iloc[test_index]

    y_train_cv = y.iloc[train_index]
    y_test_cv = y.iloc[test_index]

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_cv, y_train_cv)

    lr_pred = lr.predict(X_test_cv)

    lr_mae = mean_absolute_error(y_test_cv, lr_pred)
    lr_rmse = np.sqrt(mean_squared_error(y_test_cv, lr_pred))

    lr_scores.append([lr_mae, lr_rmse])

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=5
    )

    rf.fit(X_train_cv, y_train_cv)

    rf_pred = rf.predict(X_test_cv)

    rf_mae = mean_absolute_error(y_test_cv, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test_cv, rf_pred))

    rf_scores.append([rf_mae, rf_rmse])

    # Persistence Baseline
    baseline_pred = X_test_cv["MCLR_Average"].values

    baseline_mae = mean_absolute_error(
        y_test_cv, baseline_pred
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test_cv, baseline_pred)
    )

    baseline_scores.append([baseline_mae, baseline_rmse])


print("\nINDIVIDUAL FOLD RESULTS")

for i in range(5):

    print(f"\nFold {i+1}")

    print("Linear Regression:")
    print("MAE:", lr_scores[i][0])
    print("RMSE:", lr_scores[i][1])

    print("Random Forest:")
    print("MAE:", rf_scores[i][0])
    print("RMSE:", rf_scores[i][1])

    print("Persistence Baseline:")
    print("MAE:", baseline_scores[i][0])
    print("RMSE:", baseline_scores[i][1])


print("\nAVERAGE VALIDATION RESULTS")

print("Linear Regression:")
print("MAE:", np.mean(lr_scores, axis=0)[0])
print("RMSE:", np.mean(lr_scores, axis=0)[1])

print("\nRandom Forest:")
print("MAE:", np.mean(rf_scores, axis=0)[0])
print("RMSE:", np.mean(rf_scores, axis=0)[1])

print("\nPersistence Baseline:")
print("MAE:", np.mean(baseline_scores, axis=0)[0])
print("RMSE:", np.mean(baseline_scores, axis=0)[1])

#-----------------------------------------------------------
# =====================================
# FINAL MODEL TRAINING AND SAVING
# =====================================

import joblib

# Train final Linear Regression model
final_model = LinearRegression()

final_model.fit(X, y)

# Save trained model
joblib.dump(final_model, "final_rbi_model.pkl")

# Save feature names
joblib.dump(features, "model_features.pkl")

print("\nFINAL MODEL TRAINED SUCCESSFULLY")

print("Model: Linear Regression")

print("Training samples:", len(X))

print("Model saved as: final_rbi_model.pkl")

print("Features saved as: model_features.pkl")
#-----------------------------------------------------------
# =====================================
# FINAL MCLR PREDICTION
# =====================================

def predict_next_mclr(input_data):

    prediction = final_model.predict(input_data)[0]

    return prediction


# Get the latest available RBI data
latest_input = df[features].iloc[[-1]]

# Check missing values
if latest_input.isnull().sum().sum() == 0:

    predicted_mclr = predict_next_mclr(latest_input)

    current_mclr = latest_input["MCLR_Average"].iloc[0]

    baseline_prediction = current_mclr

    print("\nFINAL RBI MCLR PREDICTION")

    print("Latest historical MCLR:", current_mclr)

    print("Linear Regression Prediction:", round(predicted_mclr, 4))

    print("Persistence Baseline Prediction:", baseline_prediction)

else:

    print("Error: Latest input contains missing values.")