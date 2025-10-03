# problem4_standardization.py
# Purpose: Standardize training and validation data using StandardScaler
# Save standardized CSVs to data/ and update README.md

import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# --- Load training and validation data from Problem 3 ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
train_csv_path = data_folder / 'problem3_train_data.csv'
val_csv_path = data_folder / 'problem3_validation_data.csv'

train_df = pd.read_csv(train_csv_path)
val_df = pd.read_csv(val_csv_path)

# --- Separate features and labels ---
X_train = train_df[['sepal length (cm)', 'petal length (cm)']]
y_train = train_df['species']
X_val = val_df[['sepal length (cm)', 'petal length (cm)']]
y_val = val_df['species']

# --- Standardization ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit on training
X_val_scaled = scaler.transform(X_val)          # transform validation

# --- Convert back to DataFrame and add labels ---
train_scaled_df = pd.DataFrame(X_train_scaled, columns=['sepal_length', 'petal_length'])
train_scaled_df['species'] = y_train.values

val_scaled_df = pd.DataFrame(X_val_scaled, columns=['sepal_length', 'petal_length'])
val_scaled_df['species'] = y_val.values

# --- Save standardized CSVs ---
train_scaled_csv = data_folder / 'problem4_train_standardized.csv'
val_scaled_csv = data_folder / 'problem4_validation_standardized.csv'

train_scaled_df.to_csv(train_scaled_csv, index=False)
val_scaled_df.to_csv(val_scaled_csv, index=False)

print(f"Problem 4: Standardized training and validation CSVs saved in {data_folder}")

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'

md_content = "\n## Problem 4 – Preprocessing / Standardization\n\n"
md_content += "**Task:**\n- Standardize features using StandardScaler\n"
md_content += "- Fit scaler on training data and transform both training and validation\n"
md_content += "- Labels (species) are not standardized\n\n"

md_content += "**Training Data (first 5 rows after standardization):**\n\n"
md_content += "| sepal_length | petal_length | species |\n"
md_content += "|--------------|--------------|---------|\n"
for _, row in train_scaled_df.head(5).iterrows():
    md_content += f"| {row['sepal_length']:.3f} | {row['petal_length']:.3f} | {row['species']} |\n"

md_content += "\n**Validation Data (first 5 rows after standardization):**\n\n"
md_content += "| sepal_length | petal_length | species |\n"
md_content += "|--------------|--------------|---------|\n"
for _, row in val_scaled_df.head(5).iterrows():
    md_content += f"| {row['sepal_length']:.3f} | {row['petal_length']:.3f} | {row['species']} |\n"

md_content += f"\nData saved in `data/problem4_train_standardized.csv` and `data/problem4_validation_standardized.csv`.\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print(f"README.md updated with Problem 4 data previews")
