import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1. Load and prepare data
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# 2. Pre-processing: Convert text to numbers (Encoding)
# We drop customerID as it's just a name tag and doesn't help predict.
df_ml = pd.get_dummies(df.drop('customerID', axis=1), drop_first=True)

# 3. Define Features (X) and Target (y)
X = df_ml.drop('Churn_Yes', axis=1) 
y = df_ml['Churn_Yes']

# 4. Train-Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Build and Train the Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluation
print("--- MODEL PREDICTION REPORT ---")
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))