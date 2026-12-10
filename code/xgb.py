import pandas as pd
import numpy as np

# Load full dataset
df = pd.read_csv("train2024.csv")

# Get all unique Case IDs and shuffle them
all_cases = df["Case"].unique()
np.random.seed(28)  # for reproducibility
np.random.shuffle(all_cases)

# Split cases
train_cases = all_cases[:835]
test_case_groups = [all_cases[835 + i*50 : 835 + (i+1)*50] for i in range(6)]

# Get 19 rows per case into train
train_df = df[df["Case"].isin(train_cases)]
train_df.to_csv("trainxgb.csv", index=False)

# Generate test and validate files for each group
for i, test_cases in enumerate(test_case_groups, 1):
    test_df = df[df["Case"].isin(test_cases)]
    test_filename = f"testxgb{i}.csv"
    validate_filename = f"validatexgb{i}.csv"

    # Save full test set
    test_df.to_csv(test_filename, index=False)

    # Extract 'No' and last 4 columns
    validate_df = test_df.iloc[:, [1] + list(range(-4, 0))]
    validate_df.to_csv(validate_filename, index=False)

print("✅ All files generated: trainxgb.csv, testxgb1-6.csv, validatexgb1-6.csv")