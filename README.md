# Iris Classification Project

## Purpose

This project demonstrates classification of iris species using machine learning algorithms (KNN, Logistic Regression, SVM, Decision Tree, Random Forest) on selected features. It covers data selection, preprocessing, model training, evaluation, and visualization.

## How to Run

1. **Install requirements:**  
   ```
   pip install -r requirements.txt
   ```
2. **Run scripts in order:**  
   - `problem1_select_features.py`
   - `problem2_data_analysis.py`
   - `problem3_train_test_split.py`
   - `problem4_standardize.py`
   - `problem5_train_knn.py`
   - ...and so on.

3. **View results:**  
   - Outputs are saved in the `data/` and `plots/` folders.
   - Metrics and previews are summarized below.

## Folder Structure

```
iris-classification/
├── data/
├── plots/
├── scr/
├── main.py
├── README.md
├── requirements.txt
```

----------

## Problem 1: Select Features and Categories

**Task:**  
- Select two species: versicolor and virginica  
- Select two features: sepal_length and petal_length  
- Save as CSV for further analysis

**Preview of selected data (first 5 rows):**

| sepal_length | petal_length | species     |
|--------------|--------------|------------|
| 7.0          | 4.7          | versicolor |
| 6.4          | 4.5          | versicolor |
| 6.9          | 4.9          | versicolor |
| 5.5          | 4.0          | versicolor |
| 6.5          | 4.6          | versicolor |

Data saved in `data/problem1_selected_data.csv`.

----------

## Problem 2: Data Analysis

**Task:**
- Explore selected data using scatter plots, boxplots, and violin plots
- Examine feature distribution and relationships

**Scatter Plot:**
![Scatter Plot](plots/problem2_scatter_plot.png)

**Boxplot:**
![Boxplot](plots/problem2_boxplot.png)

**Violin Plot:**
![Violin Plot](plots/problem2_violinplot.png)

----------

## Problem 3: Train/Test Split

**Task:**
- Split the selected data into 75% training and 25% validation sets
- Use stratified split to preserve species distribution

**Training Data Preview (first 5 rows):**

| sepal_length | petal_length | species |
|--------------|--------------|---------|
| 6.4 | 5.3 | virginica |
| 5.6 | 4.9 | virginica |
| 6.7 | 4.4 | versicolor |
| 6.4 | 5.3 | virginica |
| 5.9 | 5.1 | virginica |

**Validation Data Preview (first 5 rows):**

| sepal_length | petal_length | species |
|--------------|--------------|---------|
| 7.7 | 6.1 | virginica |
| 5.7 | 5.0 | virginica |
| 4.9 | 4.5 | virginica |
| 6.0 | 4.5 | versicolor |
| 6.3 | 5.6 | virginica |

Data saved in `data/problem3_train_data.csv` and `data/problem3_validation_data.csv`.

----------

## Problem 4: Preprocessing / Standardization

**Task:**
- Standardize features using StandardScaler
- Fit scaler on training data and transform both training and validation
- Labels (species) are not standardized

**Training Data (first 5 rows after standardization):**

| sepal_length | petal_length | species |
|--------------|--------------|---------|
| 0.088 | 0.422 | virginica |
| -1.145 | -0.058 | virginica |
| 0.551 | -0.657 | versicolor |
| 0.088 | 0.422 | virginica |
| -0.682 | 0.182 | virginica |

**Validation Data (first 5 rows after standardization):**

| sepal_length | petal_length | species |
|--------------|--------------|---------|
| 2.092 | 1.380 | virginica |
| -0.991 | 0.062 | virginica |
| -2.224 | -0.537 | virginica |
| -0.528 | -0.537 | versicolor |
| -0.066 | 0.781 | virginica |

Data saved in `data/problem4_train_standardized.csv` and `data/problem4_validation_standardized.csv`.

----------

## Problem 5: Learning and Estimation (KNN)

**Task:**
- Train KNN classifiers with n_neighbors = 1, 3, 5
- Predict validation labels using the trained models

**Validation Predictions Preview (first 5 rows):**

| actual | k1_predicted | k3_predicted | k5_predicted |
|--------|--------------|--------------|--------------|
| virginica | virginica | virginica | virginica |
| virginica | virginica | virginica | virginica |
| virginica | versicolor | versicolor | versicolor |
| versicolor | versicolor | versicolor | versicolor |
| virginica | virginica | virginica | virginica |

Predictions saved in `data/problem5_knn_predictions.csv`.

----------

## Problem 6: Evaluation of KNN Classifier

**Task:**
- Evaluate KNN predictions with Accuracy, Precision, Recall, F1-score
- Display metrics in a table and summarize their meaning

| k | Accuracy | Precision | Recall | F1-score |
|---|----------|-----------|--------|----------|
| 1 | 0.840 | 0.833 | 0.833 | 0.833 |
| 3 | 0.800 | 0.733 | 0.917 | 0.815 |
| 5 | 0.840 | 0.786 | 0.917 | 0.846 |

**Metric meanings:**
- Accuracy: Overall correct predictions
- Precision: Correct positive predictions
- Recall: Ability to find positives
- F1-score: Balance of precision and recall

Evaluation results saved in `data/problem6_knn_evaluation.csv`.

----------

## Problem 7: Visualization of KNN Decision Boundaries

**Task:**
- Visualize KNN decision boundaries for training and validation data

**Training Data Decision Boundary:**

![KNN Training Decision Region](plots/problem7_knn_decision_train.png)

**Validation Data Decision Boundary:**

![KNN Validation Decision Region](plots/problem7_knn_decision_validation.png)

----------

## Problem 8: Other Classifiers

**Task:**
- Train Logistic Regression, SVM, Decision Tree, Random Forest
- Evaluate metrics and visualize decision boundaries

**Evaluation Metrics:**

| Classifier | Accuracy | Precision | Recall | F1-score |
|------------|---------|----------|--------|----------|
| Logistic Regression | 0.92 | 0.92 | 0.92 | 0.92 |
| SVM | 0.88 | 0.92 | 0.85 | 0.88 |
| Decision Tree | 0.84 | 0.85 | 0.85 | 0.85 |
| Random Forest | 0.84 | 0.85 | 0.85 | 0.85 |

**Logistic Regression Decision Boundary:**

![Logistic Regression](plots/problem8_logistic_regression_decision.png)

**SVM Decision Boundary:**

![SVM](plots/problem8_svm_decision.png)

**Decision Tree Decision Boundary:**

![Decision Tree](plots/problem8_decision_tree_decision.png)

**Random Forest Decision Boundary:**

![Random Forest](plots/problem8_random_forest_decision.png)

----------

## Problem 9 - Comparison With/Without Standardization

| Dataset | Accuracy | Precision | Recall | F1-score |
|---------|---------|----------|--------|----------|
| Standardized | 0.800 | 0.733 | 0.917 | 0.815 |
| Raw (No Std) | 0.840 | 0.786 | 0.917 | 0.846 |

Decision region plots:
- Standardized: ![problem9_std_decision_region.png](plots/problem9_std_decision_region.png)
- Raw (No Std): ![problem9_raw_decision_region.png](plots/problem9_raw_decision_region.png)

Observation: Standardization improves distance-based classifiers like KNN, ensuring features contribute proportionally to the distance metric.

----------

## Problem 10: Multi-Class Classification
- Features: sepal_length & petal_length
- Classifier: KNN (n_neighbors=3)
- Classes: setosa, versicolor, virginica
- Metrics (on full dataset):

```
              precision    recall  f1-score   support

      setosa      1.000     1.000     1.000        50
  versicolor      0.940     0.940     0.940        50
   virginica      0.940     0.940     0.940        50

    accuracy                          0.960       150
   macro avg      0.960     0.960     0.960       150
weighted avg      0.960     0.960     0.960       150

```
![Decision Region](plots/problem10_knn_multiclass.png)

----------

## Author

**Assignment:** Iris Classification Assignment 

**Name:** Victor Karisa  

**Date:** 03/10/2025