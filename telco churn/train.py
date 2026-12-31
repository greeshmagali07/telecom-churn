

# 1. Import libraries

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score


# 2. Load dataset

df = pd.read_csv("Telco_customer_churn.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())


# 3. Clean dataset

# Rename columns
df = df.rename(columns={
    "CustomerID": "customerID",
    "Gender": "gender",
    "Senior Citizen": "SeniorCitizen",
    "Tenure Months": "tenure",
    "Phone Service": "PhoneService",
    "Multiple Lines": "MultipleLines",
    "Internet Service": "InternetService",
    "Online Security": "OnlineSecurity",
    "Online Backup": "OnlineBackup",
    "Device Protection": "DeviceProtection",
    "Tech Support": "TechSupport",
    "Streaming TV": "StreamingTV",
    "Streaming Movies": "StreamingMovies",
    "Paperless Billing": "PaperlessBilling",
    "Payment Method": "PaymentMethod",
    "Monthly Charges": "MonthlyCharges",
    "Total Charges": "TotalCharges",
    "Churn Label": "Churn"
})

# Check Senior Citizen values
print("\nSenior Citizen Values:")
print(df["SeniorCitizen"].unique())

# Remove unnecessary columns
df = df.drop(columns=[
    "customerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
    "Churn Value", "Churn Score", "CLTV", "Churn Reason"
])

# Convert TotalCharges into numbers
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Convert churn into numbers
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})


# 4. Draw charts

df["Churn"].value_counts().plot(kind="bar")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()

df.groupby("Contract")["Churn"].mean().plot(kind="bar")
plt.title("Churn Rate by Contract")
plt.xlabel("Contract")
plt.ylabel("Churn Rate")
plt.show()

df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges vs Churn")
plt.suptitle("")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Monthly Charges")
plt.show()


# 5. Split data

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6. Encode and scale data

numeric_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_columns = [
    col for col in X.columns
    if col not in numeric_columns
]

numeric_process = Pipeline([
    ("fill_missing", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_process = Pipeline([
    ("fill_missing", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_process, numeric_columns),
    ("categorical", categorical_process, categorical_columns)
])


# 7. Create models

logistic_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

random_forest_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])


# 8. Compare models using cross-validation

print("\nComparing models...")

logistic_recall = cross_val_score(
    logistic_model,
    X_train,
    y_train,
    cv=5,
    scoring="recall"
).mean()

random_forest_recall = cross_val_score(
    random_forest_model,
    X_train,
    y_train,
    cv=5,
    scoring="recall"
).mean()

print("\nModel Comparison:")
print("Logistic Regression Recall:", logistic_recall)
print("Random Forest Recall:", random_forest_recall)


# 9. Train and test the best model

if logistic_recall >= random_forest_recall:
    best_model = logistic_model
    print("\nBest Model: Logistic Regression")
else:
    best_model = random_forest_model
    print("\nBest Model: Random Forest")

# Train selected model
best_model.fit(X_train, y_train)

# Predict test data
predictions = best_model.predict(X_test)

# Calculate performance
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)

print("\nModel Performance:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)


# 10. Save model

joblib.dump(best_model, "churn_model.pkl")

print("\nModel saved successfully!")

