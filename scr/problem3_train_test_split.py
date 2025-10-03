# problem3_train_test_split.py
# Purpose: Split selected iris data into training and validation sets
# Save CSVs to data/ and update README.md with previews

import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# --- Load selected data from Problem 1 ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
csv_path = data_folder / 'problem1_selected_data.csv'
df = pd.read_csv(csv_path)

# --- Split into training (75%) and validation (25%) ---
train_df, val_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df['species'])

# --- Save split CSVs ---
train_csv_path = data_folder / 'problem3_train_data.csv'
val_csv_path = data_folder / 'problem3_validation_data.csv'
train_df.to_csv(train_csv_path, index=False)
val_df.to_csv(val_csv_path, index=False)

print(f"Problem 3: Training and validation CSVs saved to {data_folder}")

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'

md_content = "\n## Problem 3 – Train/Test Split\n\n"
md_content += "**Task:**\n- Split the selected data into 75% training and 25% validation sets\n"
md_content += "- Use stratified split to preserve species distribution\n\n"

md_content += "**Training Data Preview (first 5 rows):**\n\n"
md_content += "| sepal_length | petal_length | species |\n"
md_content += "|--------------|--------------|---------|\n"
for _, row in train_df.head(5).iterrows():
    md_content += f"| {row['sepal length (cm)']} | {row['petal length (cm)']} | {row['species']} |\n"

md_content += "\n**Validation Data Preview (first 5 rows):**\n\n"
md_content += "| sepal_length | petal_length | species |\n"
md_content += "|--------------|--------------|---------|\n"
for _, row in val_df.head(5).iterrows():
    md_content += f"| {row['sepal length (cm)']} | {row['petal length (cm)']} | {row['species']} |\n"

md_content += f"\nData saved in `data/problem3_train_data.csv` and `data/problem3_validation_data.csv`.\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print(f"README.md updated with Problem 3 data previews")
