# problem6_evaluation.py
# Purpose: Evaluate KNN predictions using Accuracy, Precision, Recall, F1-score, Confusion Matrix
# Save evaluation CSV and update README.md

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from pathlib import Path

# --- Load KNN predictions from Problem 5 ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
pred_csv = data_folder / 'problem5_knn_predictions.csv'
pred_df = pd.read_csv(pred_csv)

# --- Initialize dictionary to store metrics ---
metrics_dict = {'k': [], 'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-score': []}

k_values = [1, 3, 5]

for k in k_values:
    y_true = pred_df['actual']
    y_pred = pred_df[f'k{k}_predicted']
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label='virginica')
    rec = recall_score(y_true, y_pred, pos_label='virginica')
    f1 = f1_score(y_true, y_pred, pos_label='virginica')
    
    metrics_dict['k'].append(k)
    metrics_dict['Accuracy'].append(acc)
    metrics_dict['Precision'].append(prec)
    metrics_dict['Recall'].append(rec)
    metrics_dict['F1-score'].append(f1)

metrics_df = pd.DataFrame(metrics_dict)

# --- Save evaluation CSV ---
eval_csv_path = data_folder / 'problem6_knn_evaluation.csv'
metrics_df.to_csv(eval_csv_path, index=False)
print(f"Problem 6: KNN evaluation metrics saved to {eval_csv_path}")

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'

md_content = "\n## Problem 6: Evaluation of KNN Classifier\n\n"
md_content += "**Task:**\n- Evaluate KNN predictions with Accuracy, Precision, Recall, F1-score\n"
md_content += "- Display metrics in a table and summarize their meaning\n\n"

md_content += "| k | Accuracy | Precision | Recall | F1-score |\n"
md_content += "|---|----------|-----------|--------|----------|\n"

for _, row in metrics_df.iterrows():
    md_content += f"| {int(row['k'])} | {row['Accuracy']:.3f} | {row['Precision']:.3f} | {row['Recall']:.3f} | {row['F1-score']:.3f} |\n"

md_content += "\n**Metric meanings:**\n"
md_content += "- Accuracy: Overall correct predictions\n"
md_content += "- Precision: Correct positive predictions\n"
md_content += "- Recall: Ability to find positives\n"
md_content += "- F1-score: Balance of precision and recall\n\n"
md_content += f"Evaluation results saved in `data/problem6_knn_evaluation.csv`.\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print(f"README.md updated with Problem 6 evaluation summary")
