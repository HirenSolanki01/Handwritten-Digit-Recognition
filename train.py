
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Create output folders
os.makedirs("artifacts", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("\n========== HANDWRITTEN DIGIT RECOGNITION ==========")

print("\n[1] Loading dataset...")

digits = load_digits()

X = digits.data
y = digits.target
images = digits.images

print("Total images:", len(X))
print("Features:", X.shape[1])
print("Image size:", images.shape[1], "x", images.shape[2])
print("Pixel range:", X.min(), "to", X.max())

print("\n[2] Performing data exploration...")

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for digit, ax in enumerate(axes.flat):
    index = np.where(y == digit)[0][0]
    ax.imshow(images[index], cmap="gray")
    ax.set_title("Digit " + str(digit))
    ax.axis("off")

plt.tight_layout()
plt.savefig("outputs/sample_digits.png")
plt.close()

counts = pd.Series(y).value_counts().sort_index()

plt.figure(figsize=(8, 5))
counts.plot(kind="bar")
plt.xlabel("Digit")
plt.ylabel("Frequency")
plt.title("Class Distribution")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.hist(X.flatten(), bins=17, edgecolor="black")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.title("Pixel Intensity Distribution")
plt.tight_layout()
plt.savefig("outputs/pixel_distribution.png")
plt.close()

print("EDA completed.")

print("\n[3] Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\n[4] Creating ML models...")

models = {
    "Dummy Baseline": Pipeline([
        ("classifier", DummyClassifier(strategy="most_frequent"))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))
    ])
}

print("\n[5] Performing 5-fold cross-validation...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro"
}

results_list = []

for name, model in models.items():

    print("\nTraining:", name)

    start = time.time()

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    runtime = time.time() - start

    results_list.append({
        "Model": name,
        "CV Accuracy": results["test_accuracy"].mean(),
        "CV Macro Precision": results["test_precision_macro"].mean(),
        "CV Macro Recall": results["test_recall_macro"].mean(),
        "CV Macro F1": results["test_f1_macro"].mean(),
        "Runtime (seconds)": runtime
    })

cv_df = pd.DataFrame(results_list)

cv_df.to_csv("artifacts/cv_results.csv", index=False)

print("\nCross-validation Results:")
print(cv_df.round(4).to_string(index=False))

plt.figure(figsize=(9, 5))
plt.bar(cv_df["Model"], cv_df["CV Accuracy"])
plt.xlabel("Model")
plt.ylabel("CV Accuracy")
plt.title("Model Comparison")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("outputs/model_comparison.png")
plt.close()

best_name = cv_df.loc[
    cv_df["CV Macro F1"].idxmax(), "Model"
]

best_model = models[best_name]

print("\nSelected model:", best_name)

print("\n[6] Training selected model...")

best_model.fit(X_train, y_train)


print("\n[7] Evaluating on held-out test data...")

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")
print("Model:", best_name)
print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

metrics = pd.DataFrame([{
    "Model": best_name,
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": f1
}])

metrics.to_csv("artifacts/final_metrics.csv", index=False)

print("\n[8] Creating confusion matrix...")

cm = confusion_matrix(y_test, y_pred, labels=np.arange(10))

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=range(10),
    yticklabels=range(10)
)

plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

print("\n[9] Analyzing incorrect predictions...")

wrong = np.where(y_test != y_pred)[0]

print("Total misclassified:", len(wrong))

if len(wrong) > 0:

    count = min(10, len(wrong))

    fig, axes = plt.subplots(2, 5, figsize=(12, 7))

    for ax in axes.flat:
        ax.axis("off")

    for i, index in enumerate(wrong[:count]):

        axes.flat[i].imshow(
            X_test[index].reshape(8, 8),
            cmap="gray"
        )

        axes.flat[i].set_title(
            f"Actual: {y_test[index]}\nPredicted: {y_pred[index]}"
        )

        axes.flat[i].axis("off")

    plt.tight_layout()
    plt.savefig("outputs/misclassified_images.png")
    plt.close()

error_matrix = cm.copy()
np.fill_diagonal(error_matrix, 0)

error_pairs = []

for actual in range(10):
    for predicted in range(10):

        if error_matrix[actual, predicted] > 0:
            error_pairs.append({
                "Actual": actual,
                "Predicted": predicted,
                "Count": int(error_matrix[actual, predicted])
            })

error_df = pd.DataFrame(error_pairs)

if not error_df.empty:
    error_df = error_df.sort_values("Count", ascending=False)
    print("\nTop confusion patterns:")
    print(error_df.head(10).to_string(index=False))

    error_df.to_csv("artifacts/error_patterns.csv", index=False)

print("\n[10] Saving trained model...")

joblib.dump(best_model, "artifacts/model.joblib")

print("Model saved successfully.")

print("\nGenerated files:")
print("artifacts/model.joblib")
print("artifacts/cv_results.csv")
print("artifacts/final_metrics.csv")
print("outputs/sample_digits.png")
print("outputs/class_distribution.png")
print("outputs/pixel_distribution.png")
print("outputs/model_comparison.png")
print("outputs/confusion_matrix.png")
if len(wrong) > 0:
    print("outputs/misclassified_images.png")

print("\n========== TRAINING COMPLETED SUCCESSFULLY ==========")
