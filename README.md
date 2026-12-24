# Consumer Complaint Resolution Analysis

## Overview
A Jupyter Notebook that predicts whether a consumer will dispute how a company resolved their complaint. The target column is `Consumer disputed?` (Yes or No).

## What the notebook does
- Loads the training and test complaint files
- Cleans the data: drops columns with too many missing values, fills missing states with the most common one, and creates date features (day, month, week and days the complaint was held)
- Explores the data with charts of complaints and disputes by product, issue, state, submission channel, company response, timely response and year
- Converts categories to dummy variables, scales the features, and uses PCA to keep 80% of the information
- Trains and compares seven classifiers on an 80/20 split: Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, KNN and XGBoost
- Picks the model with the best validation accuracy and uses it to predict the test file
- Saves the predictions to `test_output.csv` (Complaint ID and predicted `Consumer disputed?`)

## Tools
Python, Pandas, NumPy, Seaborn, Matplotlib, Scikit-learn, XGBoost, Jupyter Notebook

## How to run
1. Install the packages: `pip install pandas numpy seaborn matplotlib scikit-learn xgboost notebook`
2. Put `Consumer_Complaints_train.csv` and `Consumer_Complaints_test.csv` in the project folder (they are not included in this repository).
3. Run `Consumer Complaint Resolution Analysis.ipynb` from top to bottom.

## Limitations
- The dataset is not included, so the notebook cannot be run from this repository alone.
- Models are compared on accuracy only. If far fewer complaints are disputed than not, accuracy alone can be misleading.
- The test file has no answers, so the predictions in `test_output.csv` are not checked.
