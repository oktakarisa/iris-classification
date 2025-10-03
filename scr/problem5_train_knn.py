# problem5_train_knn.py
# Purpose: Train KNN classifier with k=1,3,5 and predict validation labels
# Save predictions to data/ and update README.md

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path

# --- Load standardized train and validation data from Problem 4 ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
train_csv = data_folder / 'problem4_train_standardized.csv'
val_csv = data_folder / 'problem4_validation_standardized.csv'

train_df = pd.read_csv(train_csv)
val_df = pd.read_csv(val_csv)

# --- Separate features and labels ---
X_train = train_df[['sepal_length', 'petal_length']]
y_train = train_df['species']
X_val = val_df[['sepal_length', 'petal_length']]
y_val = val_df['species']

# --- Train KNN classifiers with multiple n_neighbors ---
k_values = [1, 3, 5]
predictions_dict = {}

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_val)
    predictions_dict[f'k{k}_predicted'] = y_pred

# --- Combine predictions into DataFrame ---
pred_df = pd.DataFrame(predictions_dict)
pred_df['actual'] = y_val.values

# --- Save predictions CSV ---
pred_csv_path = data_folder / 'problem5_knn_predictions.csv'
pred_df.to_csv(pred_csv_path, index=False)
print(f"Problem 5: KNN predictions saved to {pred_csv_path}")

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'

md_content = "\n## Problem 5 – Learning and Estimation (KNN)\n\n"
md_content += "**Task:**\n- Train KNN classifiers with n_neighbors = 1, 3, 5\n"
md_content += "- Predict validation labels using the trained models\n\n"

md_content += "**Validation Predictions Preview (first 5 rows):**\n\n"
# Create markdown table header
md_content += "| actual | k1_predicted | k3_predicted | k5_predicted |\n"
md_content += "|--------|--------------|--------------|--------------|\n"

# Add first 5 rows
for i in range(5):
    md_content += f"| {pred_df['actual'][i]} | {pred_df['k1_predicted'][i]} | {pred_df['k3_predicted'][i]} | {pred_df['k5_predicted'][i]} |\n"

md_content += f"\nPredictions saved in `data/problem5_knn_predictions.csv`.\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print(f"README.md updated with Problem 5 predictions preview")
