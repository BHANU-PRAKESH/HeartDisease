# RunModel.py
import pandas as pd
import joblib

# 1. Load model & scaler
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# 2. Load test data
test_data = pd.read_csv("training.csv")

# ⚠️ Drop target column if it exists (we don’t need it for prediction)
if "target" in test_data.columns:
    X_test = test_data.drop("target", axis=1)
else:
    X_test = test_data

# 3. Scale features
X_scaled = scaler.transform(X_test)

# 4. Predict
predictions = model.predict(X_scaled)

# 5. Add predictions as a new column
test_data["prediction"] = predictions

# 6. Save to new CSV
test_data.to_csv("test_with_predictions.csv", index=False)

print("✅ Predictions added and saved to test_with_predictions.csv")
