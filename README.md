# Telco Customer Churn Prediction

This project predicts whether a telecom customer is likely to leave the company, using machine learning.

## Dataset
IBM Telco Customer Churn dataset (`Telco_customer_churn.csv`).

## Tools used
Python, pandas, matplotlib, scikit-learn, joblib

## Steps
1. Cleaned the data and removed columns that are not needed or that reveal the answer.
2. Drew charts to study churn.
3. Split the data into 80% training and 20% testing.
4. Filled missing values, scaled numbers and encoded text.
5. Compared Logistic Regression and Random Forest using cross-validation (recall).
6. Tested the better model and saved it.

## Results
| Item | Value |
|---|---|
| Best model | [model name] |
| Accuracy | [value] |
| Precision | [value] |
| Recall | [value] |

## Key findings
- [Finding from the churn count chart]
- [Finding from the contract chart]
- [Finding from the monthly charges chart]

## Files
- `train.py`: trains, compares and saves the model
- `predict.py`: predicts churn for one customer

## How to run
1. Put `Telco_customer_churn.csv` in the same folder.
2. Install the libraries: `pip install pandas matplotlib scikit-learn joblib`
3. Train the model: `python train.py`
4. Predict: `python predict.py`
