import pandas as pd

# create data automatically
data = {
    'income': [20000, 30000, 50000, 80000, 15000, 25000, 40000, 90000, 100000, 12000],
    'loan_amount': [5000, 8000, 15000, 20000, 25000, 30000, 45000, 10000, 5000, 15000],
    'default': [0, 0, 0, 0, 1, 1, 1, 0, 0, 1]
}

df = pd.DataFrame(data)

# save CSV
df.to_csv('loan_data.csv', index=False)

print("✅ CSV file created automatically!")


import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
import os

print("🚀 Program started...")

# models folder create
os.makedirs('models', exist_ok=True)

# load CSV (same folder मध्ये आहे म्हणून direct)
df = pd.read_csv('loan_data.csv')

# column names clean (space problem fix)
df.columns = df.columns.str.strip()

print("✅ Columns found:", df.columns)
print(df.head())

# check required columns
required_cols = ['income', 'loan_amount', 'default']
for col in required_cols:
    if col not in df.columns:
        print(f"❌ Missing column: {col}")
        exit()

# features & target
x = df[['income', 'loan_amount']]
y = df['default']

# train model
model = LogisticRegression()
model.fit(x, y)

# save model
model_path = 'models/credit_model.pkl'
joblib.dump(model, model_path)

print("🎉 Model trained successfully!")
print("📁 Model saved at:", model_path)