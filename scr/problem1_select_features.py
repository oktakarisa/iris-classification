# problem1_select_features.py
# Purpose: Select versicolor & virginica, use sepal_length & petal_length, save CSV, update README.md

import pandas as pd
from sklearn.datasets import load_iris
from pathlib import Path

# --- Load Iris dataset ---
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# --- Select only versicolor and virginica ---
df_binary = df[df['species'].isin(['versicolor', 'virginica'])]

# --- Select only sepal_length and petal_length ---
df_selected = df_binary[['sepal length (cm)', 'petal length (cm)', 'species']]

# --- Ensure data folder exists ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
data_folder.mkdir(exist_ok=True)

# --- Save CSV ---
csv_path = data_folder / 'problem1_selected_data.csv'
df_selected.to_csv(csv_path, index=False)
print(f"Problem 1: Selected features and categories saved to {csv_path}")

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'

# Prepare markdown table header
md_content = "\n## Problem 1 – Select Features and Categories\n\n"
md_content += "**Task:**\n- Select two species: versicolor and virginica\n"
md_content += "- Select two features: sepal_length and petal_length\n"
md_content += "- Save as CSV for further analysis\n\n"
md_content += "**Preview of selected data (first 5 rows):**\n\n"
md_content += "| sepal_length | petal_length | species |\n"
md_content += "|--------------|--------------|---------|\n"

# Add first 5 rows from df_selected
for _, row in df_selected.head(5).iterrows():
    md_content += f"| {row['sepal length (cm)']} | {row['petal length (cm)']} | {row['species']} |\n"

md_content += f"\nData saved in `data/problem1_selected_data.csv`.\n"

# Append to README.md
with open(readme_path, "a") as f:
    f.write(md_content)

print(f"README.md updated with Problem 1 preview")
