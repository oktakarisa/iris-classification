# problem7_visualization.py
# Purpose: Visualize KNN decision boundaries for training and validation data
# Fix: encode labels numerically for contourf plotting

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Use Agg backend for GitBash
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# --- Load standardized train and validation data ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
train_csv = data_folder / 'problem4_train_standardized.csv'
val_csv = data_folder / 'problem4_validation_standardized.csv'

train_df = pd.read_csv(train_csv)
val_df = pd.read_csv(val_csv)

X_train = train_df[['sepal_length', 'petal_length']].values
y_train = train_df['species'].values
X_val = val_df[['sepal_length', 'petal_length']].values
y_val = val_df['species'].values

# --- Encode labels numerically ---
le = LabelEncoder()
y_train_num = le.fit_transform(y_train)  # 0,1
y_val_num = le.transform(y_val)
classes = le.classes_

# --- Create plots folder if not exists ---
plots_folder = Path(__file__).resolve().parent.parent / 'plots'
plots_folder.mkdir(exist_ok=True)

# --- Define decision region function ---
def decision_region(X, y_num, model, step=0.01, title="decision region", xlabel="xlabel", ylabel="ylabel", target_names=["versicolor", "virginica"], filename="decision_region.png"):
    scatter_color = ["red", "blue"]
    contourf_color = ["pink", "skyblue"]
    n_class = len(np.unique(y_num))

    mesh_f0, mesh_f1 = np.meshgrid(
        np.arange(np.min(X[:,0])-0.5, np.max(X[:,0])+0.5, step),
        np.arange(np.min(X[:,1])-0.5, np.max(X[:,1])+0.5, step)
    )
    mesh = np.c_[np.ravel(mesh_f0), np.ravel(mesh_f1)]
    
    # Predict labels and encode numerically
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

    # Save plot
    plt.savefig(plots_folder / filename)
    plt.close()
    print(f"Saved plot: {filename}")

# --- Train KNN model (using k=3 as example) ---
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# --- Generate decision region plots ---
decision_region(X_train, y_train_num, knn, title="KNN Decision Region - Training", filename="problem7_knn_decision_train.png")
decision_region(X_val, y_val_num, knn, title="KNN Decision Region - Validation", filename="problem7_knn_decision_validation.png")

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'
md_content = "\n## Problem 7 - Visualization of KNN Decision Boundaries\n\n"
md_content += "**Task:**\n- Visualize KNN decision boundaries for training and validation data\n\n"
md_content += "**Training Data Decision Boundary:**\n\n"
md_content += "![KNN Training Decision Region](plots/problem7_knn_decision_train.png)\n\n"
md_content += "**Validation Data Decision Boundary:**\n\n"
md_content += "![KNN Validation Decision Region](plots/problem7_knn_decision_validation.png)\n\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print(f"README.md updated with Problem 7 visualization links")
