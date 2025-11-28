import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ML Models
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Neural Network
import tensorflow as tf
from tensorflow.keras import models, layers


# LOAD DATASET

csv_path = r"C:\Users\14374\Desktop\CVI\Assignment2\Assignment2\Q2\mnist_train.csv"

print("Loading MNIST CSV...")
df = pd.read_csv(csv_path)

data = df.values
X = data[:, 1:] / 255.0
y = data[:, 0]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Dataset loaded successfully.\n")


# -----------------------------------------------------
# MODEL 1 — SVM
# -----------------------------------------------------
print("Training SVM...")
svm = SVC()
svm.fit(X_train, y_train)
pred_svm = svm.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, pred_svm))


# -----------------------------------------------------
# MODEL 2 — KNN
# -----------------------------------------------------
print("\nTraining KNN...")
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
pred_knn = knn.predict(X_test)
print("KNN Accuracy:", accuracy_score(y_test, pred_knn))


# -----------------------------------------------------
# MODEL 3 — Random Forest
# -----------------------------------------------------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, pred_rf))


# -----------------------------------------------------
# MODEL 4 — Logistic Regression
# -----------------------------------------------------
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=300)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, pred_lr))


# -----------------------------------------------------
# MODEL 5 — Neural Network (TensorFlow)
# -----------------------------------------------------
print("\nTraining Neural Network...")

nn = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(256, activation="relu"),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

nn.compile(optimizer="adam",
           loss="sparse_categorical_crossentropy",
           metrics=["accuracy"])

nn.fit(X_train, y_train, epochs=5, batch_size=64, verbose=1)

loss, acc = nn.evaluate(X_test, y_test)
print("Neural Network Accuracy:", acc)


print("\n-----------------------------------")
print("ALL MODELS TRAINED SUCCESSFULLY ")
print("-----------------------------------")

import matplotlib.pyplot as plt

accuracies = {
    "SVM": accuracy_score(y_test, pred_svm),
    "KNN": accuracy_score(y_test, pred_knn),
    "Random Forest": accuracy_score(y_test, pred_rf),
    "Logistic Regression": accuracy_score(y_test, pred_lr),
    "Neural Network": acc
}

plt.figure(figsize=(8,5))
plt.bar(accuracies.keys(), accuracies.values(),
        color=["blue", "green", "orange", "purple", "red"])
plt.title("Q2 – MNIST Classification Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(axis="y")
plt.show()

