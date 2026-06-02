import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
df = pd.read_csv("/Users/app/Downloads/drive-download-20260502T092631Z-3-001/student_performance.csv")

print("Columns before dropping:", df.columns)

# Remove unwanted columns
df = df.drop(columns=["student_id", "final_score"], errors='ignore')

# Remove missing values
df = df.dropna()

# Target and Features
y = df["passed"]
X = df.drop(columns=["passed"])

# 🔹 FIX: Encode categorical columns dynamically 
encoders = {}
# Select all columns that are NOT numeric (this catches 'object', 'string', 'bool', etc.)
categorical_cols = X.select_dtypes(exclude=['number']).columns

for col in categorical_cols:
    le = LabelEncoder()
    # Convert to string first just to be safe from mixed types
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# Encode target variable
y_le = LabelEncoder()
y = y_le.fit_transform(y.astype(str))

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save everything for the Flask app
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(encoders, open("encoders.pkl", "wb"))
pickle.dump(y_le, open("target_encoder.pkl", "wb"))
pickle.dump(list(X.columns), open("features.pkl", "wb"))

print("Model trained and saved successfully ✅")