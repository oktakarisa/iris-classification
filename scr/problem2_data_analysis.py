# problem2_data_analysis.py
# Purpose: Explore selected iris data with scatter, box, and violin plots
# Save plots to plots/ and update README.md with linked images

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Prevents segmentation fault on GitBash
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --- Load selected data from Problem 1 ---
data_folder = Path(__file__).resolve().parent.parent / 'data'
csv_path = data_folder / 'problem1_selected_data.csv'
df = pd.read_csv(csv_path)

# --- Ensure plots folder exists ---
plots_folder = Path(__file__).resolve().parent.parent / 'plots'
plots_folder.mkdir(exist_ok=True)

# --- Scatter plot ---
scatter_path = plots_folder / 'problem2_scatter_plot.png'
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', style='species', s=100)
plt.title('Problem 2: Scatter Plot of Selected Features')
plt.savefig(scatter_path)
plt.close()

# --- Boxplot ---
boxplot_path = plots_folder / 'problem2_boxplot.png'
sns.boxplot(data=df, x='species', y='sepal length (cm)')
plt.title('Problem 2: Boxplot of Sepal Length by Species')
plt.savefig(boxplot_path)
plt.close()

# --- Violin plot ---
violin_path = plots_folder / 'problem2_violinplot.png'
sns.violinplot(data=df, x='species', y='petal length (cm)')
plt.title('Problem 2: Violin Plot of Petal Length by Species')
plt.savefig(violin_path)
plt.close()

print(f"Problem 2: Plots saved in {plots_folder}")

# --- Update README.md ---
readme_path = Path(__file__).resolve().parent.parent / 'README.md'

md_content = "\n## Problem 2 – Data Analysis\n\n"
md_content += "**Task:**\n- Explore selected data using scatter plots, boxplots, and violin plots\n"
md_content += "- Examine feature distribution and relationships\n\n"
md_content += "**Scatter Plot:**\n"
md_content += f"![Scatter Plot](plots/{scatter_path.name})\n\n"
md_content += "**Boxplot:**\n"
md_content += f"![Boxplot](plots/{boxplot_path.name})\n\n"
md_content += "**Violin Plot:**\n"
md_content += f"![Violin Plot](plots/{violin_path.name})\n\n"

with open(readme_path, "a") as f:
    f.write(md_content)

print(f"README.md updated with Problem 2 plots")
