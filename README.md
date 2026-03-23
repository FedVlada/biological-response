# biological-response
---

# Predicting a Biological Response

This project focuses on building machine learning models to predict a biological response based on molecular data. The dataset, typical of a Kaggle competition, consists of a large number of features (D1-D1776) representing various molecular properties, with the goal of accurately classifying a binary biological activity.

## Project Overview

The primary objective is to develop and compare classification models to predict the `Activity` column. We aim to find the best-performing model by tuning hyperparameters and evaluating performance on a held-out test set. The key metric for evaluation is **F1-score**, given the slight class imbalance in the dataset.

This notebook serves as an exploration of two main machine learning algorithms:
- **Random Forest Classifier**: An ensemble of decision trees, known for its robustness and ability to handle high-dimensional data.
- **Logistic Regression**: A linear model, which is simpler, more interpretable, and often used as a baseline.

The project also demonstrates the use of different hyperparameter optimization techniques, comparing `GridSearchCV`, `RandomizedSearchCV`, and more advanced Bayesian optimization with `Optuna` and `Hyperopt`.

## Dataset

- **File**: `_train_sem09 (1).csv`
- **Size**: 3751 samples and 1777 columns (1 target column + 1776 feature columns).
- **Target**: `Activity` (Binary: 1 and 0). The class distribution is roughly balanced (54.2% for class 1, 45.8% for class 0), so no significant class imbalance handling is needed.

## Data Preprocessing

As noted in the notebook, the data is ready for modeling. No initial preprocessing (like scaling or missing value imputation) is required. The dataset is split into training and testing sets with a 80/20 split using `train_test_split`, with stratification to maintain class distribution.

## Methodology

The project is structured into the following stages:

### 1. Random Forest (RF) Tuning

- **GridSearchCV**: A systematic grid search over `n_estimators`, `max_depth`, and `min_samples_leaf`.
    - Best Parameters: `{'max_depth': 15, 'min_samples_leaf': 1, 'n_estimators': 200}`
    - Test F1-score: **0.81**
- **Hyperopt**: A Bayesian optimization approach for hyperparameter search.
    - Best Parameters: `{'max_depth': 28.0, 'min_samples_leaf': 2.0, 'n_estimators': 250.0}`
    - Test F1-score: **0.80**
- **Visualization**: A heatmap is used to visualize the performance of the Random Forest model across different `max_depth` and `min_samples_leaf` parameters.

### 2. Logistic Regression (LR) Tuning

- **RandomizedSearchCV**: A random search over a wider range of `C`, `penalty`, and `solver` parameters. This method is more efficient than a grid search for large hyperparameter spaces.
    - Best Parameters: `{'C': 0.32263157894736844, 'penalty': 'l1', 'solver': 'saga'}`
    - Test F1-score: **0.78**
- **Optuna**: A more advanced Bayesian optimization framework for hyperparameter tuning, with visualizations for optimization history and hyperparameter importance.
    - Best Parameters: `{'C': 0.018635439863773196, 'solver': 'sag'}`
    - Test F1-score: **0.78**
- **Visualizations**: Optuna provides rich visualizations, including:
    - Optimization history plot showing the best F1-score over trials.
    - Hyperparameter importance bar chart.
    - Parallel coordinate plot to show the relationship between hyperparameters and the objective value.

## Results & Comparison

The following table summarizes the best F1-scores achieved by each model and tuning method on the test set:

| Model | Optimization Method | Test F1-score |
| :--- | :--- | :--- |
| **Random Forest** | `GridSearchCV` | **0.81** |
| Random Forest | `Hyperopt` | 0.80 |
| Logistic Regression | `RandomizedSearchCV` | 0.78 |
| Logistic Regression | `Optuna` | 0.78 |

**Key Observation:** The Random Forest model, especially when tuned with `GridSearchCV`, outperforms the Logistic Regression model, achieving an F1-score of 0.81 on the test data. This suggests that the complex, non-linear relationships between the molecular features and the biological response are better captured by the ensemble method.

## Requirements

The project requires the following Python libraries:

```bash
numpy
pandas
matplotlib
seaborn
scikit-learn
hyperopt
optuna
plotly
```

You can install them using `pip`:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn hyperopt optuna plotly
```

## Usage

1.  Place the dataset file `_train_sem09 (1).csv` in the same directory as the notebook.
2.  Run the notebook cells sequentially.
3.  The notebook will output the best hyperparameters and test F1-scores for each model, as well as generate visualizations for analysis.

## Conclusion

This project demonstrates a comparative study of machine learning models for a biological prediction task. It highlights the practical use of various hyperparameter optimization techniques. The **Random Forest classifier** emerged as the best model for this specific dataset, achieving a robust F1-score of 0.81 on unseen data. The analysis also showcases the power of visualization tools like `seaborn` and `optuna` for understanding model performance and the tuning process.
