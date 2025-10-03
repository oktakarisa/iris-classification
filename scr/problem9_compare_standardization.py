# problem9_compare_standardization.py
# Purpose: Compare model performance with and without standardization, visualize decision regions, update README.md

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Use Agg backend for GitBash
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# --- Fix for scr module import ---
root_path = Path(__file__).resolve().parent.parent
sys.path.append(str(root_path))
from scr.problem7_visualization import decision_region  # Import decision_region function

# --- Paths ---
data_folder = root_path / 'data'
plots_folder = root_path / 'plots'
plots_folder.mkdir(exist_ok=True)
readme_path = root_path / 'README.md'

# --- Load training and validation data ---
train_std = pd.read_csv(data_folder / 'problem4_train_standardized.csv')
val_std = pd.read_csv(data_folder / 'problem4_validation_standardized.csv')
train_raw = pd.read_csv(data_folder / 'problem3_train_data.csv')
val_raw = pd.read_csv(data_folder / 'problem3_validation_data.csv')

# --- Rename columns to be consistent ---
for df in [train_std, val_std, train_raw, val_raw]:
    df.rename(columns={'sepal length (cm)': 'sepal_length',
                       'petal length (cm)': 'petal_length'}, inplace=True)

# --- Helper to prepare X and y ---
def prepare_X_y(df):
    X = df[['sepal_length','petal_length']].values
    y = df['species'].values
    return X, y

# Prepare data
X_train_std, y_train_std = prepare_X_y(train_std)
X_val_std, y_val_std = prepare_X_y(val_std)
X_train_raw, y_train_raw = prepare_X_y(train_raw)
X_val_raw, y_val_raw = prepare_X_y(val_raw)

# --- Function to train, predict, evaluate, save plot ---
def train_evaluate_plot(X_train, y_train, X_val, y_val, title_prefix, filename_suffix):
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_val)

    # Metrics
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, pos_label='virginica')
    rec = recall_score(y_val, y_pred, pos_label='virginica')
    f1 = f1_score(y_val, y_pred, pos_label='virginica')
    cm = confusion_matrix(y_val, y_pred)

    # Save decision region
    plot_file = plots_folder / f"{filename_suffix}_decision_region.png"
    decision_region(X_val, y_val, knn, title=f"{title_prefix} Decision Region", filename=plot_file)

    return acc, prec, rec, f1, cm, plot_file

# --- Standardized data ---
acc_std, prec_std, rec_std, f1_std, cm_std, plot_std = train_evaluate_plot(
    X_train_std, y_train_std, X_val_std, y_val_std,
    "Standardized", "problem9_std"
)

# --- Raw data (no standardization) ---
acc_raw, prec_raw, rec_raw, f1_raw, cm_raw, plot_raw = train_evaluate_plot(
    X_train_raw, y_train_raw, X_val_raw, y_val_raw,
    "Raw (No Standardization)", "problem9_raw"
)

# --- Update README.md ---
md_content = "\n## Problem 9 - Comparison With/Without Standardization\n\n"
md_content += "| Dataset | Accuracy | Precision | Recall | F1-score |\n"
md_content += "|---------|---------|----------|--------|----------|\n"
md_content += f"| Standardized | {acc_std:.3f} | {prec_std:.3f} | {rec_std:.3f} | {f1_std:.3f} |\n"
md_content += f"| Raw (No Std) | {acc_raw:.3f} | {prec_raw:.3f} | {rec_raw:.3f} | {f1_raw:.3f} |\n\n"
md_content += f"Decision region plots:\n- Standardized: ![{plot_std.name}](plots/{plot_std.name})\n"
md_content += f"- Raw (No Std): ![{plot_raw.name}](plots/{plot_raw.name})\n\n"
md_content += "Observation: Standardization improves distance-based classifiers like KNN, ensuring features contribute proportionally to the distance metric.\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print("Problem 9 completed: README.md updated with comparison metrics and plots")
