import pandas as pd

# Load the dataset
df = pd.read_csv("Ratios_and_Rates.csv")

# Display basic information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Information:")
print(df.info())
print("\nRows with missing values:")
print(df[df.isnull().any(axis=1)])

print("\nDate range:")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
print("Start date:", df["date"].min())
print("End date:", df["date"].max())

print("\nMCLR sample values:")
print(df["MCLR (Overnight)"].head(20).to_list())

print("\nUnique MCLR values:")
print(df["MCLR (Overnight)"].value_counts().head(20))
# Remove the completely empty row for inspection
clean_df = df.dropna(how="all").copy()

# Count available and unavailable MCLR values
mclr = clean_df["MCLR (Overnight)"].astype(str).str.strip()

print("\nMCLR Availability:")
print("Available:", (mclr != "-").sum())
print("Unavailable:", (mclr == "-").sum())

# Display dates where MCLR is available
available_mclr = clean_df[mclr != "-"]

print("\nFirst 10 dates with available MCLR:")
print(available_mclr[["date", "MCLR (Overnight)"]].head(10))

print("\nLast 10 dates with available MCLR:")
print(available_mclr[["date", "MCLR (Overnight)"]].tail(10))
# Reload original dataset
raw_df = pd.read_csv("Ratios_and_Rates.csv")

# Clean date text and convert dates
date_text = raw_df["date"].astype(str).str.replace(".", "", regex=False).str.strip()
converted_dates = pd.to_datetime(
    date_text, format="%b %d, %Y", errors="coerce"
)

print("\nInvalid date records:")
print(raw_df.loc[converted_dates.isna() & raw_df["date"].notna(), "date"])

print("\nTotal invalid dates:", converted_dates.isna().sum())

print("\nSpecial MCLR values:")
print(
    raw_df["MCLR (Overnight)"].value_counts().loc[
        lambda x: x.index.isin(["-", "0.00/0.00", "*", "**"])
    ]
)
# Create a working copy
clean_df = df.copy()

# Remove completely empty rows
clean_df = clean_df.dropna(how="all")

# Convert date column
clean_df["date"] = pd.to_datetime(
    clean_df["date"], errors="coerce"
)

# Sort dates from oldest to newest
clean_df = clean_df.sort_values("date")

# Remove rows where MCLR is unavailable
clean_df = clean_df[
    clean_df["MCLR (Overnight)"].notna() &
    (clean_df["MCLR (Overnight)"] != "-")
].copy()

print("\nCleaned Dataset Shape:", clean_df.shape)

print("\nMCLR values after filtering:")
print(clean_df["MCLR (Overnight)"].value_counts().head())

print("\nDate range after filtering:")
print(clean_df["date"].min(), "to", clean_df["date"].max())
# Remove zero MCLR values
clean_df = clean_df[
    clean_df["MCLR (Overnight)"] != "0.00/0.00"
].copy()

# Convert MCLR range into average
def convert_mclr(value):
    numbers = value.split("/")
    return (float(numbers[0]) + float(numbers[1])) / 2

clean_df["MCLR_Average"] = clean_df[
    "MCLR (Overnight)"
].apply(convert_mclr)

print("\nDataset after MCLR conversion:")
print(clean_df[["date", "MCLR (Overnight)", "MCLR_Average"]].head(10))

print("\nFinal dataset shape:", clean_df.shape)

print("\nMCLR data type:")
print(clean_df["MCLR_Average"].dtype)
print("\nMissing values after cleaning:")
print(clean_df.isnull().sum())

print("\nDataset information:")
print(clean_df.info())

print("\nStatistical summary:")
print(clean_df["MCLR_Average"].describe())
# Remove rows with missing dates
clean_df = clean_df.dropna(subset=["date"]).copy()

# Sort dates from oldest to newest
clean_df = clean_df.sort_values("date").reset_index(drop=True)

print("\nDataset after removing missing dates:")
print("Shape:", clean_df.shape)

print("\nDate range:")
print("Start:", clean_df["date"].min())
print("End:", clean_df["date"].max())

print("\nMissing dates:", clean_df["date"].isnull().sum())
print("\nColumn data types:")
print(clean_df.dtypes)

print("\nNumeric columns:")
print(clean_df.select_dtypes(include=["number"]).columns.tolist())

print("\nText columns:")
print(clean_df.select_dtypes(include=["object"]).columns.tolist())
text_columns = [
    "Marginal Standing Facility (MSF) Rate",
    "Base Rate",
    "Term Deposit Rate >1 Year",
    "Savings Deposit Rate",
    "91-Day Treasury Bill (Primary) Yield",
    "10-Year G-Sec Par Yield (FBIL)"
]

for col in text_columns:
    print(f"\n{col}")
    print(clean_df[col].unique()[:15])
# Convert columns containing ranges into averages

def convert_range(value):
    value = str(value).strip()

    if "/" in value:
        numbers = value.split("/")
        return (float(numbers[0]) + float(numbers[1])) / 2

    try:
        return float(value)
    except ValueError:
        return None


columns_to_convert = [
    "Marginal Standing Facility (MSF) Rate",
    "Base Rate",
    "Term Deposit Rate >1 Year",
    "Savings Deposit Rate",
    "91-Day Treasury Bill (Primary) Yield",
    "182-Day Treasury Bill (Primary) Yield",
    "364-Day Treasury Bill (Primary) Yield",
    "10-Year G-Sec Par Yield (FBIL)"
]

for col in columns_to_convert:
    clean_df[col] = clean_df[col].apply(convert_range)

print("\nConverted Columns:")
print(clean_df[columns_to_convert].dtypes)

print("\nMissing Values After Conversion:")
print(clean_df[columns_to_convert].isnull().sum())
# Fill missing values using median

columns_to_fill = [
    "182-Day Treasury Bill (Primary) Yield",
    "364-Day Treasury Bill (Primary) Yield"
]

for col in columns_to_fill:
    clean_df[col] = clean_df[col].fillna(clean_df[col].median())

print("\nMissing values after filling:")
print(clean_df[columns_to_fill].isnull().sum())

print("\nFinal dataset shape:")
print(clean_df.shape)
# Select features for Machine Learning
features = [
    "Statutory Liquidity Ratio",
    "Policy Repo Rate",
    "Reverse Repo Rate",
    "Marginal Standing Facility (MSF) Rate",
    "Bank Rate",
    "Base Rate",
    "Term Deposit Rate >1 Year",
    "Savings Deposit Rate",
    "Call Money Rate (Weighted Average)",
    "91-Day Treasury Bill (Primary) Yield",
    "182-Day Treasury Bill (Primary) Yield",
    "364-Day Treasury Bill (Primary) Yield",
    "10-Year G-Sec Par Yield (FBIL)"
]

X = clean_df[features]
y = clean_df["MCLR_Average"]

print("\nUpdated Feature Shape:", X.shape)
print("Target Shape:", y.shape)
print("Missing values in X:", X.isnull().sum().sum())
import matplotlib.pyplot as plt

# 1. Repo Rate vs MCLR
plt.figure(figsize=(8, 5))

plt.scatter(
    clean_df["Policy Repo Rate"],
    clean_df["MCLR_Average"]
)

plt.xlabel("Policy Repo Rate (%)")
plt.ylabel("MCLR Average (%)")
plt.title("Repo Rate vs MCLR")
plt.grid(True)

plt.show()
plt.figure(figsize=(10, 5))

plt.plot(
    clean_df["date"],
    clean_df["MCLR_Average"],
    marker="o"
)

plt.xlabel("Date")
plt.ylabel("MCLR Average (%)")
plt.title("MCLR Changes Over Time")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.show()
# Correlation Analysis

import matplotlib.pyplot as plt

correlation_data = X.copy()
correlation_data["MCLR_Average"] = y

corr = correlation_data.corr()

plt.figure(figsize=(12, 9))

plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90
)

plt.yticks(
    range(len(corr.columns)),
    corr.columns
)

plt.title("Correlation Heatmap of Banking Indicators")
plt.tight_layout()
plt.show()
# Correlation values with MCLR

mclr_correlation = corr["MCLR_Average"].sort_values(
    ascending=False
)

print("\nCorrelation with MCLR:")
print(mclr_correlation)

print("\nFeatures with zero variation:")
print(X.nunique()[X.nunique() <= 1])
clean_df.to_csv("cleaned_rbi_data.csv", index=False)
print("Cleaned dataset saved successfully!")