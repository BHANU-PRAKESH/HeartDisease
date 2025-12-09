import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# 1. Load dataset
data = pd.read_csv("training.csv")  # Replace with your file name

# 2. Separate features (X) and target (y)
X = data.drop("target", axis=1)
y = data["target"]
# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Feature scaling (important for KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train KNN model
knn = KNeighborsClassifier(n_neighbors=5)  # You can tune n_neighbors
knn.fit(X_train_scaled, y_train)

# 6. Evaluate model
y_pred = knn.predict(X_test_scaled)
print("✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Save model & scaler for later use (Flask/React)
joblib.dump(knn, "knn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# 8. Predict for your given row
input_row = pd.DataFrame([{
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
}])

# Scale input row
input_scaled = scaler.transform(input_row)

# Predict
prediction = knn.predict(input_scaled)
print("🔮 Prediction for your input row:", prediction[0])  # 0 = No Disease, 1 = Disease
