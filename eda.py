import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cleaned_rbi_data.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date")

print("Dataset Shape:", df.shape)
print(df.head())


print("\nStatistical Summary:")
print(df.describe())


plt.figure(figsize=(12, 6))

plt.plot(df["date"], df["MCLR_Average"],
         label="MCLR")

plt.plot(df["date"], df["Policy Repo Rate"],
         label="Repo Rate")

plt.plot(df["date"], df["Bank Rate"],
         label="Bank Rate")

plt.xlabel("Date")
plt.ylabel("Interest Rate (%)")
plt.title("RBI Interest Rate Trends")

plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("RBI Interest Rate Correlation Heatmap")
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))

sns.histplot(df["MCLR_Average"], bins=15, kde=True)

plt.title("MCLR Distribution")
plt.xlabel("MCLR Average")
plt.ylabel("Frequency")

plt.show()


plt.figure(figsize=(8, 5))

sns.boxplot(y=df["MCLR_Average"])

plt.title("MCLR Outlier Detection")

plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=df["Term Deposit Rate >1 Year"],
    y=df["MCLR_Average"]
)

plt.title("Term Deposit Rate vs MCLR")
plt.xlabel("Term Deposit Rate")
plt.ylabel("MCLR Average")

plt.show()

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(14, 10))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("RBI Interest Rate Correlation Heatmap")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

sns.histplot(
    df["MCLR_Average"],
    bins=15,
    kde=True
)

plt.title("MCLR Distribution")
plt.xlabel("MCLR Average (%)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()



plt.figure(figsize=(8, 5))

sns.boxplot(y=df["MCLR_Average"])

plt.title("MCLR Outlier Detection")
plt.ylabel("MCLR Average (%)")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=df["Term Deposit Rate >1 Year"],
    y=df["MCLR_Average"]
)

plt.title("Term Deposit Rate vs MCLR")
plt.xlabel("Term Deposit Rate (%)")
plt.ylabel("MCLR Average (%)")

plt.tight_layout()
plt.show()
# Check date intervals

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

df["Date_Difference"] = df["date"].diff().dt.days

print("\nDate Interval Summary:")
print(df["Date_Difference"].describe().to_string())

print("\nFirst 15 Date Intervals:")
print(df[["date", "Date_Difference"]].head(15).to_string(index=False))

