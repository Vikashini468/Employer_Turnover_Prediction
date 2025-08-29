# Credit Card Fraud Detection using Machine Learning

##  Project Overview
This project builds a machine learning model to detect fraudulent credit card transactions.  
The dataset is **highly imbalanced** (~0.17% fraud cases), so performance is evaluated using **Precision, Recall, and PR-AUC** instead of accuracy.

## Dataset
- File: `hr.csv`  
- Rows: 15,000  
- Columns: 10  
- Example columns: `satisfaction_level`, `last_evaluation`, `number_project`, `average_montly_hours`, `time_spend_company`, `Work_accident`, `left`, `promotion_last_5years`, `Department`, `salary`.

Note: The dataset is originally HR-related; it has been adapted for fraud prediction modeling purposes.

## Features
- Data preprocessing (handling imbalance, encoding, scaling).
- Model training with ML algorithms (Logistic Regression, Random Forest, etc.).
- Evaluation metrics: **Precision, Recall, PR-AUC**.

##  Requirements
Install dependencies with:
```bash
pip install -r requirements.txt

How to Run

Clone this repository:

git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection


Create and activate environment:

conda create -n tf_env python=3.9 -y
conda activate tf_env


Install requirements:

pip install -r requirements.txt


Run the notebook:

jupyter notebook prediction.ipynb

Results:

Since fraud detection datasets are imbalanced, focus is given to:

Precision (How many detected frauds are actual frauds).

Recall (How many frauds were detected out of total frauds).

PR-AUC (Trade-off between precision and recall).
