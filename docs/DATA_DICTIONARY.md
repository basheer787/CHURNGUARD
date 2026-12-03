# Data and model input contract

Common IBM Telco features: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.

Target: `Churn` (Yes/No). Identifier: `customerID` (exclude from model input). Inspect your actual downloaded file; do not assume a different dataset copy has identical columns or categories. The final React form and API schema must match the features actually used by the trained pipeline. Bulk input must not include `Churn`.
