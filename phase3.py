import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the cleaned data from Phase 2
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df['Churn_Numeric'] = df['Churn'].map({'Yes': 1, 'No': 0})

# --- ANALYSIS 1: Contract Type vs Churn ---
# This is usually the #1 driver of churn in Telecom.
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='Contract', hue='Churn')
plt.title('Churn by Contract Type')
plt.savefig('contract_churn.png') # Saves chart to your folder
print("✅ Created Contract Analysis")

# --- ANALYSIS 2: Monthly Charges Distribution ---
# Do people who pay more leave more often?
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True)
plt.title('Distribution of Monthly Charges by Churn')
plt.savefig('monthly_charges_dist.png')
print("✅ Created Revenue Distribution")

# --- ANALYSIS 3: Correlation Heatmap ---
# Which numbers are most related to churn?
plt.figure(figsize=(12, 8))
numeric_df = df.select_dtypes(include=['number'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
print("✅ Created Correlation Matrix")

plt.show()
# ... (at the bottom of your code)
print("✅ Phase 3: Visualizations Generated Successfully")
print(f"Check your folder for: contract_churn.png, monthly_charges_dist.png, and correlation_heatmap.png")

# This will force the windows to open on your Mac
plt.show()