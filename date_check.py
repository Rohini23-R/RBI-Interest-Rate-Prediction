import pandas as pd

# Load cleaned dataset
df = pd.read_csv("cleaned_rbi_data.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Sort dates
df = df.sort_values("date")

# Calculate date differences
df["Date_Difference"] = df["date"].diff().dt.days

# Display results
print("\nDate Interval Summary:")
print(df["Date_Difference"].describe().to_string())

print("\nFirst 15 Date Intervals:")
print(
    df[["date", "Date_Difference"]]
    .head(15)
    .to_string(index=False)
)
print("\nDate Interval Frequency:")
print(df["Date_Difference"].value_counts().head(15))

print("\nIntervals greater than 7 days:")
print(
    df[df["Date_Difference"] > 7]
    [["date", "Date_Difference"]]
    .to_string(index=False)
)