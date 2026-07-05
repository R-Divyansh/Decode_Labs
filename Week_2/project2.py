"""
DecodeLabs Internship - Project 2
Data Classification Using AI (Supervised Learning)

Goal: Build a basic classification model using the Iris dataset.
Pipeline (IPO Framework):
    INPUT   -> Load Iris data, scale features (StandardScaler)
    PROCESS -> Train-test split, apply K-Nearest Neighbors (KNN)
    OUTPUT  -> Confusion Matrix, F1 Score, Accuracy

Author: Div
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)


# ---------------------------------------------------------------------
# STEP 1: LOAD AND UNDERSTAND THE DATASET  (INPUT)
# ---------------------------------------------------------------------
def load_data():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="species")
    class_names = iris.target_names

    print("=" * 60)
    print("STEP 1: DATASET OVERVIEW")
    print("=" * 60)
    print(f"Samples: {X.shape[0]}  |  Features: {X.shape[1]}  |  Classes: {len(class_names)}")
    print(f"Class names: {list(class_names)}")
    print("\nFirst 5 rows:\n", X.head())
    print("\nClass balance:\n", y.value_counts().sort_index())
    print()
    return X, y, class_names


# ---------------------------------------------------------------------
# STEP 2: TRAIN-TEST SPLIT  (PROCESS)
# ---------------------------------------------------------------------
def split_data(X, y, test_size=0.2, random_state=42):
    # stratify=y keeps class proportions equal in train/test (important
    # for the 3-class balanced Iris dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y, shuffle=True
    )
    print("=" * 60)
    print("STEP 2: TRAIN-TEST SPLIT")
    print("=" * 60)
    print(f"Training samples: {len(X_train)}  |  Test samples: {len(X_test)}")
    print()
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# STEP 3: FEATURE SCALING  (INPUT - "The Gatekeeper Rule")
# ---------------------------------------------------------------------
def scale_features(X_train, X_test):
    # Fit the scaler ONLY on training data to avoid data leakage,
    # then apply the same transformation to the test data.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("=" * 60)
    print("STEP 3: FEATURE SCALING (StandardScaler)")
    print("=" * 60)
    print("Mean after scaling (train):", np.round(X_train_scaled.mean(axis=0), 3))
    print("Std  after scaling (train):", np.round(X_train_scaled.std(axis=0), 3))
    print()
    return X_train_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------
# STEP 4: FIND THE OPTIMAL K (Elbow Method - "Tuning the Engine")
# ---------------------------------------------------------------------
def find_best_k(X_train, y_train, X_test, y_test, k_max=20):
    error_rates = []
    k_range = range(1, k_max + 1)

    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        error_rates.append(np.mean(preds != y_test))

    best_k = k_range[int(np.argmin(error_rates))]

    print("=" * 60)
    print("STEP 4: CHOOSING OPTIMAL K")
    print("=" * 60)
    print(f"Best K found: {best_k}  (lowest error rate = {min(error_rates):.4f})")
    print()

    # Plot the elbow curve
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, error_rates, marker="o", linestyle="--", color="steelblue")
    plt.scatter([best_k], [min(error_rates)], color="orange", s=120, zorder=5, label=f"Best K = {best_k}")
    plt.title("Elbow Method: Error Rate vs K Value")
    plt.xlabel("K Value")
    plt.ylabel("Error Rate")
    plt.xticks(list(k_range))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("elbow_plot.png", dpi=150)
    plt.close()

    return best_k


# ---------------------------------------------------------------------
# STEP 5: TRAIN THE FINAL MODEL  (PROCESS - scikit-learn workflow)
# ---------------------------------------------------------------------
def train_model(X_train, y_train, k):
    model = KNeighborsClassifier(n_neighbors=k)  # INSTANTIATE
    model.fit(X_train, y_train)                  # FIT
    return model


# ---------------------------------------------------------------------
# STEP 6: EVALUATE THE MODEL  (OUTPUT)
# ---------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, class_names):
    predictions = model.predict(X_test)  # PREDICT

    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")
    cm = confusion_matrix(y_test, predictions)

    print("=" * 60)
    print("STEP 6: OUTPUT VALIDATION")
    print("=" * 60)
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 Score (macro): {f1:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions, target_names=class_names))

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title("Confusion Matrix - KNN on Iris Dataset")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    return acc, f1, cm


# ---------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------
def main():
    X, y, class_names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    best_k = find_best_k(X_train_scaled, y_train, X_test_scaled, y_test)
    model = train_model(X_train_scaled, y_train, best_k)
    evaluate_model(model, X_test_scaled, y_test, class_names)

    print("=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("Saved: elbow_plot.png, confusion_matrix.png")


if __name__ == "__main__":
    main()