import pandas as pd

# Load the data
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Step A: The TotalCharges Fix
# We convert strings to numbers. 'coerce' turns empty spaces into NaN.
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Step B: Drop Missing Values
# We remove the rows that became NaN (there should be 11).
df.dropna(subset=['TotalCharges'], inplace=True)

# Step C: Simplify Categories
# We change 'No internet service' to 'No' across multiple columns.
cols_to_clean = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                 'TechSupport', 'StreamingTV', 'StreamingMovies']
for col in cols_to_clean:
    df[col] = df[col].replace('No internet service', 'No')

# Step D: Encode the Target
# Turn 'Yes'/'No' into 1/0 so we can calculate the average.
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# --- THE RESULTS (Crucial for visibility) ---
print("✅ Phase 2: Data Cleaning Complete")
print(f"Total Rows Remaining: {len(df)}") # Should be 7032
print(f"TotalCharges Data Type: {df['TotalCharges'].dtype}") # Should be float64
print(f"Current Churn Rate: {df['Churn'].mean():.2%}") # Should be ~26.58%