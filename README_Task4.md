# AI & ML Task 4 — Classification Models, Evaluation Metrics & Handling Imbalanced Data

**Student:** Ujjwal Bhardwaj  
**College:** Institute of Technical Education and Research (ITER), SOA University, Bhubaneswar

---

## Project Overview

This project is **Task 4** of an Artificial Intelligence & Machine Learning internship.

The objective of this task is to understand binary classification, evaluate classification models using multiple evaluation metrics, analyze class distribution, handle class imbalance, and compare different classification approaches.

The **Breast Cancer dataset from scikit-learn** was used for the experiment.

---

## Objectives

The main objectives of this task are:

- Perform binary classification.
- Split the dataset into training and testing sets.
- Apply feature scaling.
- Train a baseline Logistic Regression model.
- Create and interpret a confusion matrix.
- Evaluate models using Accuracy, Precision, Recall and F1-Score.
- Generate an ROC Curve and calculate ROC-AUC.
- Analyze class distribution.
- Handle class imbalance using `class_weight="balanced"`.
- Compare Logistic Regression, Balanced Logistic Regression and Decision Tree.
- Select the best-performing model based on multiple evaluation metrics.

---

## Dataset

The project uses the **Breast Cancer dataset** available through scikit-learn.

### Dataset Details

- **Samples:** 569
- **Features:** 30 numerical features
- **Target:** Binary classification

### Target Classes

```text
0 = Malignant
1 = Benign
```

---

## Technologies and Libraries

- Python
- Jupyter Notebook
- pandas
- NumPy
- matplotlib
- scikit-learn

---

## Methodology

The project follows this workflow:

1. Import required libraries.
2. Load the Breast Cancer dataset.
3. Inspect the dataset and target classes.
4. Analyze class distribution.
5. Split the data using an 80/20 train-test split.
6. Use stratification to maintain class proportions.
7. Apply `StandardScaler` to the training and testing features.
8. Train baseline Logistic Regression.
9. Evaluate the model using a confusion matrix.
10. Calculate Accuracy, Precision, Recall and F1-Score.
11. Generate the ROC Curve and calculate ROC-AUC.
12. Train Balanced Logistic Regression using `class_weight="balanced"`.
13. Train a Decision Tree Classifier.
14. Compare all models.
15. Select the final model based on the evaluation results.

---

## Data Preprocessing

The dataset was split using:

```python
test_size=0.20
random_state=42
stratify=y
```

Feature scaling was performed using `StandardScaler`.

The scaler was fitted only on the training data:

```python
X_train_scaled = scaler.fit_transform(X_train)
```

and then applied to the test data:

```python
X_test_scaled = scaler.transform(X_test)
```

This prevents information from the test set from leaking into the training process.

---

## Models Used

### 1. Logistic Regression

A standard Logistic Regression model was trained as the baseline classifier.

### 2. Balanced Logistic Regression

A second Logistic Regression model was trained using:

```python
class_weight="balanced"
```

This gives greater importance to the class with fewer samples and allows the effect of class weighting to be evaluated.

### 3. Decision Tree Classifier

A Decision Tree Classifier was trained and compared with both Logistic Regression approaches.

---

## Evaluation Metrics

The following metrics were used:

### Accuracy

Measures the proportion of total predictions that are correct.

### Precision

Measures how many predicted positive cases were actually positive.

### Recall

Measures how many actual positive cases were correctly identified.

### F1-Score

Provides a balance between Precision and Recall.

### ROC-AUC

Measures the model's ability to distinguish between the two classes. A value closer to 1 indicates stronger discrimination.

---

## Confusion Matrix

A confusion matrix was used to examine the different types of predictions:

- **True Positive (TP):** Positive class correctly predicted.
- **True Negative (TN):** Negative class correctly predicted.
- **False Positive (FP):** Negative class incorrectly predicted as positive.
- **False Negative (FN):** Positive class incorrectly predicted as negative.

The confusion matrix provides more information about model errors than accuracy alone.

---

## Class Imbalance Handling

Class distribution was examined before model evaluation.

To investigate class weighting, a Balanced Logistic Regression model was trained using:

```python
class_weight="balanced"
```

The balanced model was compared with the baseline Logistic Regression using Accuracy, Precision, Recall, F1-Score and ROC-AUC.

In this experiment, class weighting did not improve the overall test-set performance because the balanced model had lower Recall and F1-Score than the baseline Logistic Regression.

---

## Model Comparison

The final test-set results were:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.9825** | **0.9861** | **0.9861** | **0.9861** | **0.9954** |
| Balanced Logistic Regression | 0.9561 | 0.9855 | 0.9444 | 0.9645 | **0.9954** |
| Decision Tree | 0.9123 | 0.9559 | 0.9028 | 0.9286 | 0.9157 |

---

## ROC-AUC Comparison

The ROC-AUC results were:

```text
Logistic Regression           : 0.9954
Balanced Logistic Regression  : 0.9954
Decision Tree                 : 0.9157
```

Both Logistic Regression approaches demonstrated excellent class-discrimination ability.

---

## Final Model

### 🏆 Logistic Regression

Logistic Regression was selected as the final model.

### Final Results

```text
Accuracy  : 0.9825
Precision : 0.9861
Recall    : 0.9861
F1-Score  : 0.9861
ROC-AUC   : 0.9954
```

### Why Logistic Regression?

Logistic Regression achieved:

- The highest Accuracy.
- The highest Recall.
- The highest F1-Score.
- An excellent ROC-AUC.
- Better overall test-set performance than the Balanced Logistic Regression and Decision Tree.

Although Balanced Logistic Regression achieved the same ROC-AUC after rounding, its Recall and F1-Score were lower.

The Decision Tree performed lower across the main evaluation metrics, particularly Recall, F1-Score and ROC-AUC.

Therefore, based on the observed test-set results, **Logistic Regression was selected as the final model**.

---

## Project Files

```text
TASK_4/
│
├── AI_ML_Task4_Classification_Evaluation.ipynb
├── AI_ML_Task4_Report.pdf
└── README.md
```

### Jupyter Notebook

`AI_ML_Task4_Classification_Evaluation.ipynb` contains the complete implementation, including:

- Dataset loading
- Data inspection
- Class distribution analysis
- Train-test split
- Feature scaling
- Logistic Regression
- Confusion Matrix
- Classification metrics
- ROC Curve and ROC-AUC
- Balanced Logistic Regression
- Decision Tree
- Final model comparison
- Final model selection

### PDF Report

`AI_ML_Task4_Report.pdf` contains the written explanation of:

- Classification approach
- Evaluation metrics
- Confusion matrix
- Class imbalance
- Model comparison
- ROC-AUC analysis
- Final model justification
- Conclusion

---

## How to Run the Project

### 1. Install Python

Python 3.x is required.

### 2. Install required libraries

```bash
py -m pip install pandas numpy scikit-learn matplotlib jupyter
```

### 3. Open the notebook

Open:

```text
AI_ML_Task4_Classification_Evaluation.ipynb
```

in VS Code with the Jupyter extension.

### 4. Select the Python environment

Select the Python environment containing the required libraries.

### 5. Run the notebook

Run the cells from top to bottom.

---

## Conclusion

This project demonstrates the importance of using multiple evaluation metrics for classification rather than relying only on accuracy.

The experiment covered binary classification, feature scaling, confusion-matrix analysis, Precision, Recall, F1-Score, ROC-AUC, class imbalance handling and model comparison.

Among the three evaluated approaches, **Logistic Regression** achieved the strongest overall test-set performance and was selected as the final model.

---

## Author

**Ujjwal Bhardwaj**  
**Institute of Technical Education and Research (ITER), SOA University, Bhubaneswar**
