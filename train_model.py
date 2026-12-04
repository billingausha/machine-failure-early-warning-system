import csv
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load dataset
X = []
y = []

with open("ai4i2020.csv", "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:

        # Convert machine Type into numbers
        if row["Type"] == "L":
            type_value = 0
        elif row["Type"] == "M":
            type_value = 1
        else:
            type_value = 2

        # Input features
        features = [
            type_value,
            float(row["Air temperature [K]"]),
            float(row["Process temperature [K]"]),
            float(row["Rotational speed [rpm]"]),
            float(row["Torque [Nm]"]),
            float(row["Tool wear [min]"])
        ]

        X.append(features)

        # Target
        y.append(int(row["Machine failure"]))


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)


# Train model
model.fit(X_train, y_train)


# Test model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)


# Save trained model
joblib.dump(model, "machine_failure_model.pkl")


# Display results
print("======================================")
print(" MACHINE FAILURE EARLY WARNING SYSTEM")
print("======================================")

print("\nModel training completed!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nModel saved successfully!")
print("File: machine_failure_model.pkl")