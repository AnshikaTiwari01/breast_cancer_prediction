# 🧠 Breast Cancer Prediction Project (Simplified Manual Input)

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Load Dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset shape:", X.shape)
print("Target labels:", data.target_names)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Logistic Regression Model
log_reg = LogisticRegression(max_iter=5000)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)

print("\n🔹 Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# 5. KNN Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

print("\n🔹 KNN Results")
print("Accuracy:", accuracy_score(y_test, y_pred_knn))

# 6. Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=data.target_names, yticklabels=data.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# 7. Manual Simplified Input
print("\n🔹 Manual Prediction (Simplified)")
print("Enter only 3 key features (others will be filled with average values).")

# Use dataset mean values for all features
manual_input = X.mean().values  

# Important features to ask from user
important_features = ["mean radius", "mean texture", "mean smoothness"]

for feature in important_features:
    val = input(f"{feature} (default={X[feature].mean():.2f}): ")
    if val.strip() != "":
        manual_input[X.columns.get_loc(feature)] = float(val)

# Reshape for prediction
manual_input = np.array(manual_input).reshape(1, -1)

# Predict with both models
pred_lr = log_reg.predict(manual_input)[0]
pred_knn = knn.predict(manual_input)[0]

print("\nPrediction Results:")
print(f"Logistic Regression → {data.target_names[pred_lr]}")
print(f"KNN → {data.target_names[pred_knn]}")
