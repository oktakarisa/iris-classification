import subprocess
import sys

problem_scripts = [
    "scr/problem1_select_features.py",
    "scr/problem2_data_analysis.py",
    "scr/problem3_train_test_split.py",
    "scr/problem4_standardization.py",
    "scr/problem5_train_knn.py",
    "scr/problem6_evaluation.py",
    "scr/problem7_visualization.py",
    "scr/problem8_other_methods.py",
    "scr/problem9_compare_standardization.py",
    "scr/problem10_multiclass_classification.py"
]

for script in problem_scripts:
    print(f"\n=== Running {script} ===")
    subprocess.run([sys.executable, script])
