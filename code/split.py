import pandas as pd

# Load the full dataset
df = pd.read_csv("train2024.csv")

# Row counts
n_total = len(df)
n_train = int(n_total*0.8)
n_test = n_total - n_train
print(f"Total rows: {n_total}, Train rows: {n_train}, Test rows: {n_test}")

# Split into train and test
train_df = df.iloc[:n_train].copy()
test_df = df.iloc[n_train:].copy()

# Save train.csv (first 80%)
train_df.to_csv("train.csv", index=False)

# Save test.csv (last 20%)
test_df.to_csv("test.csv", index=False)

# Extract only 'No' and last 4 columns for validate.csv
validate_df = test_df.iloc[:, [1] + list(range(-4, 0))]  # 2nd column + last 4 columns
validate_df.to_csv("validate.csv", index=False)

print("✅ Split complete: train.csv, test.csv, validate.csv generated.")
