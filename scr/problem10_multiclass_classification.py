# problem10_multiclass_classification.py
# Purpose: Multi-class classification with all iris types

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# --- Paths ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
plots_folder = Path(__file__).resolve().parent.parent / 'plots'
plots_folder.mkdir(exist_ok=True)
readme_path = Path(__file__).resolve().parent.parent / 'README.md'

# --- Load iris dataset (all 3 classes) ---
from sklearn.datasets import load_iris
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# --- Select features ---
df_selected = df[['sepal length (cm)', 'petal length (cm)', 'species']].copy()
df_selected.rename(columns={'sepal length (cm)': 'sepal_length',
                            'petal length (cm)': 'petal_length'}, inplace=True)

# --- Standardize features ---
scaler = StandardScaler()
X_std = scaler.fit_transform(df_selected[['sepal_length', 'petal_length']])
y = df_selected['species'].values

# --- Train KNN ---
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_std, y)

# --- Local function: multi-class decision region ---
def decision_region_multiclass(X, y, model, title="Decision Region", filename="decision_region.png"):
    from matplotlib.colors import ListedColormap
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    classes = le.classes_
    n_class = len(classes)
    
    h = 0.02
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    mesh = np.c_[xx.ravel(), yy.ravel()]
    
    y_pred = model.predict(mesh)
    y_pred_encoded = le.transform(y_pred)
    y_pred_encoded = y_pred_encoded.reshape(xx.shape)
    
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    
    plt.figure(figsize=(6,5))
    plt.contourf(xx, yy, y_pred_encoded, alpha=0.3, cmap=cmap_light)
    plt.scatter(X[:,0], X[:,1], c=y_encoded, cmap=cmap_bold, edgecolor='k', s=50)
    plt.xlabel('Sepal length')
    plt.ylabel('Petal length')
    plt.title(title)
    plt.savefig(filename)
    plt.close()
    print(f"Saved plot: {filename}")

# --- Save decision region plot ---
plot_file = plots_folder / "problem10_knn_multiclass.png"
decision_region_multiclass(X_std, y, knn, title="KNN Multi-class Decision Region", filename=plot_file)

# --- Compute metrics ---
y_pred = knn.predict(X_std)
report = classification_report(y, y_pred, digits=3)
print(report)

# --- Update README.md ---
md_content = "\n## Problem 10 – Multi-Class Classification\n"
md_content += "- Features: sepal_length & petal_length\n"
md_content += "- Classifier: KNN (n_neighbors=3)\n"
md_content += "- Classes: setosa, versicolor, virginica\n"
md_content += "- Metrics (on full dataset):\n\n"
md_content += "```\n" + report + "\n```\n"
md_content += f"![Decision Region](plots/{plot_file.name})\n"

with open(readme_path, "a") as f:
    f.write(md_content)
print("README.md updated with Problem 10 metrics and plot")
