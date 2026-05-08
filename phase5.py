import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ... (Quick Reload and Train from Phase 4) ...
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df_ml = pd.get_dummies(df.drop('customerID', axis=1), drop_first=True)
X = df_ml.drop('Churn_Yes', axis=1)
y = df_ml['Churn_Yes']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- PHASE 5: FEATURE IMPORTANCE ---
importances = pd.Series(model.feature_importances_, index=X.columns)
top_10 = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
top_10.plot(kind='barh', color='teal')
plt.title('Top 10 Drivers of Customer Churn')
plt.xlabel('Relative Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("✅ Phase 5: Business Insights Generated")
plt.show()