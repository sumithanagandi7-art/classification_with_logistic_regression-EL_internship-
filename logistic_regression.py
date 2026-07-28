import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score,
    roc_curve
)

# -------------------------------
# Load Dataset
# -------------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print("Dataset Shape:", X.shape)

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Standardization
# -------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# Logistic Regression Model
# -------------------------------

model = LogisticRegression()

model.fit(X_train, y_train)

# -------------------------------
# Predictions
# -------------------------------

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

# -------------------------------
# Evaluation
# -------------------------------

print("\nAccuracy :", accuracy_score(y_test,y_pred))
print("Precision:", precision_score(y_test,y_pred))
print("Recall   :", recall_score(y_test,y_pred))
print("ROC AUC  :", roc_auc_score(y_test,y_prob))

# -------------------------------
# Confusion Matrix
# -------------------------------

cm = confusion_matrix(y_test,y_pred)

disp = ConfusionMatrixDisplay(cm)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")

plt.show()

# -------------------------------
# ROC Curve
# -------------------------------

fpr,tpr,thresholds = roc_curve(y_test,y_prob)

plt.figure(figsize=(6,5))

plt.plot(fpr,tpr,label="ROC Curve")

plt.plot([0,1],[0,1],'r--')

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig("roc_curve.png")

plt.show()

# -------------------------------
# Threshold Example
# -------------------------------

threshold = 0.4

custom_prediction = (y_prob >= threshold).astype(int)

print("\nUsing Threshold =",threshold)

print("Accuracy :",accuracy_score(y_test,custom_prediction))
print("Precision:",precision_score(y_test,custom_prediction))
print("Recall   :",recall_score(y_test,custom_prediction))