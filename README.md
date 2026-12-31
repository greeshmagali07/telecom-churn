# Telco Customer Churn Prediction

## Project Overview

This project uses Machine Learning to predict whether a telecom customer is likely to leave the company (churn) based on their service usage, contract details, and billing information.

The goal is to help telecom companies identify customers who may leave and take steps to improve customer retention.

## Dataset

- **Dataset:** Telco Customer Churn
- **Source:** IBM Telco Customer Churn dataset
- **Total Records:** 7,043 customers
- **Target Column:** Churn Label
- **Features:** Customer information, services, contract details, and billing information.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Machine Learning Models

Two classification algorithms were trained and compared:

1. Logistic Regression
2. Random Forest Classifier

The models were compared using 5-fold cross-validation based on recall. The model with the higher recall score was selected for final testing.

## Project Workflow

1. Loaded the customer churn dataset.
2. Cleaned the data and handled missing values.
3. Visualized customer churn patterns using charts.
4. Split the dataset into training and testing sets.
5. Applied feature scaling and one-hot encoding.
6. Trained Logistic Regression and Random Forest models.
7. Compared the models using cross-validation.
8. Evaluated the selected model using accuracy, precision, and recall.
9. Saved the trained model using Joblib.
10. Predicted customer churn using new customer details.

## Project Structure

```text
Telco-Customer-Churn/
│
├── train.py
├── predict.py
├── Telco_customer_churn.csv
├── churn_model.pkl
└── README.md
```

## Installation

Install the required Python libraries:

```bash
pip install pandas scikit-learn matplotlib joblib
```

## How to Run

**Step 1: Train the model**

```bash
python train.py
```

This trains and compares the models, displays evaluation results, and saves the selected model as `churn_model.pkl`.

**Step 2: Make predictions**

```bash
python predict.py
```

Enter the customer details when prompted. The program displays the predicted churn probability and whether the customer is likely to leave or stay.

## Model Evaluation

The selected model is evaluated using:

- **Accuracy:** Measures the overall correctness of predictions.
- **Precision:** Measures how many predicted churn customers actually churned.
- **Recall:** Measures how many actual churn customers were correctly identified.

## Sample Prediction

The prediction program accepts customer information such as:

- Gender
- Senior Citizen
- Tenure
- Internet Service
- Contract Type
- Monthly Charges
- Total Charges

It then predicts whether the customer is likely to leave the company.

## Future Improvements

- Try additional machine learning algorithms.
- Improve model performance through hyperparameter tuning.
- Build a simple web interface for customer churn prediction.
- Deploy the model as a web application.

## Conclusion

This project demonstrates how Machine Learning can be used to analyze telecom customer data and predict customer churn. It helped me understand data preprocessing, classification algorithms, model evaluation, and making predictions using a trained model.

## How to run
1. Put `Telco_customer_churn.csv` in the same folder.
2. Install the libraries: `pip install pandas matplotlib scikit-learn joblib`
3. Train the model: `python train.py`
4. Predict: `python predict.py`
