

# 1. Import libraries

import pandas as pd
import joblib


# 2. Load saved model

model = joblib.load("churn_model.pkl")

print("Churn Prediction Model Loaded Successfully!")


# 3. Enter customer details

gender = input("Gender (Male/Female): ")
senior = input("Senior Citizen (Yes/No): ")
partner = input("Partner (Yes/No): ")
dependents = input("Dependents (Yes/No): ")

tenure = int(input("Tenure Months: "))

phone = input("Phone Service (Yes/No): ")
multiple_lines = input("Multiple Lines (Yes/No/No phone service): ")

internet = input("Internet Service (DSL/Fiber optic/No): ")
security = input("Online Security (Yes/No/No internet service): ")
backup = input("Online Backup (Yes/No/No internet service): ")
protection = input("Device Protection (Yes/No/No internet service): ")
support = input("Tech Support (Yes/No/No internet service): ")
tv = input("Streaming TV (Yes/No/No internet service): ")
movies = input("Streaming Movies (Yes/No/No internet service): ")

contract = input("Contract (Month-to-month/One year/Two year): ")
paperless = input("Paperless Billing (Yes/No): ")

payment = input(
    "Payment Method (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic)): "
)

monthly = float(input("Monthly Charges: "))
total = float(input("Total Charges: "))


# 4. Convert customer details into a DataFrame

customer = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple_lines,
    "InternetService": internet,
    "OnlineSecurity": security,
    "OnlineBackup": backup,
    "DeviceProtection": protection,
    "TechSupport": support,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])


# 5. Predict churn

prediction = model.predict(customer)

probability = model.predict_proba(customer)[0][1]


# 6. Display result

print("\nCustomer Churn Prediction")

print("Churn Probability:", round(probability * 100, 2), "%")

if prediction[0] == 1:
    print("Result: Customer is likely to leave.")
else:
    print("Result: Customer is likely to stay.")
