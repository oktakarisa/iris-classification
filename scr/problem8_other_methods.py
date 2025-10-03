# problem8_other_methods.py
# Purpose: Apply Logistic Regression, SVM, Decision Tree, Random Forest
# Evaluate metrics, visualize decision boundaries, update README.md

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Use Agg backend for GitBash
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- Load standardized train and validation data ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
train_df = pd.read_csv(data_folder / 'problem4_train_standardized.csv')
val_df = pd.read_csv(data_folder / 'problem4_validation_standardized.csv')

X_train = train_df[['sepal_length', 'petal_length']].values
y_train = train_df['species'].values
X_val = val_df[['sepal_length', 'petal_length']].values
y_val = val_df['species'].values

# --- Encode labels numerically ---
le = LabelEncoder()
y_train_num = le.fit_transform(y_train)
y_val_num = le.transform(y_val)
classes = le.classes_

# --- Create plots folder if not exists ---
plots_folder = Path(__file__).resolve().parent.parent / 'plots'
plots_folder.mkdir(exist_ok=True)

# --- Decision region function ---
def decision_region(X, y_num, model, step=0.01, title="decision region", xlabel="xlabel", ylabel="ylabel", target_names=["versicolor", "virginica"], filename="decision_region.png"):
    scatter_color = ["red", "blue"]
    contourf_color = ["pink", "skyblue"]
    n_class = len(np.unique(y_num))

    mesh_f0, mesh_f1 = np.meshgrid(
        np.arange(np.min(X[:,0])-0.5, np.max(X[:,0])+0.5, step),
        np.arange(np.min(X[:,1])-0.5, np.max(X[:,1])+0.5, step)
    )
    mesh = np.c_[np.ravel(mesh_f0), np.ravel(mesh_f1)]
    
    y_pred = le.transform(model.predict(mesh)).reshape(mesh_f0.shape)

    plt.figure(figsize=(6,5))
    plt.contourf(mesh_f0, mesh_f1, y_pred, n_class-1, cmap=ListedColormap(contourf_color))
    plt.contour(mesh_f0, mesh_f1, y_pred, n_class-1, colors="y", linewidths=2, alpha=0.5)

    for i, target in enumerate(np.unique(y_num)):
        plt.scatter(X[y_num==target,0], X[y_num==target,1], s=60, color=scatter_color[i], label=target_names[i], marker="o")
    
    patches = [mpatches.Patch(color=scatter_color[i], label=target_names[i]) for i in range(n_class)]
    plt.legend(handles=patches)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(plots_folder / filename)
    plt.close()
    print(f"Saved plot: {filename}")

# --- Define classifiers ---
classifiers = {
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

# --- Metrics table ---
metrics_table = "| Classifier | Accuracy | Precision | Recall | F1-score |\n"
metrics_table += "|------------|---------|----------|--------|----------|\n"

# --- Train, evaluate, visualize ---
for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    y_pred_val = clf.predict(X_val)

    acc = accuracy_score(y_val, y_pred_val)
    prec = precision_score(y_val, y_pred_val, pos_label="versicolor")
    rec = recall_score(y_val, y_pred_val, pos_label="versicolor")
    f1 = f1_score(y_val, y_pred_val, pos_label="versicolor")

    metrics_table += f"| {name} | {acc:.2f} | {prec:.2f} | {rec:.2f} | {f1:.2f} |\n"

    # Visualize
    plot_filename = f"problem8_{name.lower().replace(' ','_')}_decision.png"
    decision_region(X_val, y_val_num, clf, title=f"{name} Decision Region", filename=plot_filename)

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'
md_content = "\n## Problem 8 – Other Classifiers\n\n"
md_content += "**Task:**\n- Train Logistic Regression, SVM, Decision Tree, Random Forest\n"
md_content += "- Evaluate metrics and visualize decision boundaries\n\n"
md_content += "**Evaluation Metrics:**\n\n"
md_content += metrics_table + "\n"

# Add plots links
for name in classifiers.keys():
    plot_filename = f"plots/problem8_{name.lower().replace(' ','_')}_decision.png"
    md_content += f"**{name} Decision Boundary:**\n\n![{name}]({plot_filename})\n\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print("README.md updated with Problem 8 metrics and visualizations")
