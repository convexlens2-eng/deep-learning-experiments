"""
EXPERIMENT 5: EFFECT OF HIDDEN LAYERS AND HYPERPARAMETERS ON ANN
Breast Cancer Wisconsin dataset is included with scikit-learn.
Compares several ANN architectures and learning rates, then evaluates
the best validation-accuracy model on the held-out test set.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target.to_numpy()
class_names = list(data.target_names)

print("BREAST CANCER WISCONSIN DATASET DETAILS")
print("Total records:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", list(X.columns))
print("Classes:", class_names)
print("Class counts:\n", pd.Series(y).map(dict(enumerate(class_names))).value_counts())
print("\nFirst 10 records:\n", X.head(10).to_string())

plt.figure(figsize=(7, 5))
sns.histplot(X["mean radius"], bins=25, kde=True)
plt.title("Breast Cancer Dataset - Mean Radius Distribution")
plt.xlabel("Mean radius")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Separate validation data is used to compare configurations fairly.
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

configs = [
    {"name": "1 hidden layer (16)", "units": [16], "lr": 0.001},
    {"name": "2 hidden layers (32,16)", "units": [32, 16], "lr": 0.001},
    {"name": "2 layers, lower LR", "units": [32, 16], "lr": 0.0005},
    {"name": "3 hidden layers (64,32,16)", "units": [64, 32, 16], "lr": 0.001}
]

results = []
best_model = None
best_history = None
best_config = None
best_val_accuracy = -1

for config in configs:
    print("\nTraining configuration:", config["name"])
    model = keras.Sequential()
    model.add(layers.Input(shape=(X_fit.shape[1],)))
    for units in config["units"]:
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(0.2))
    model.add(layers.Dense(1, activation="sigmoid"))
    optimizer = keras.optimizers.Adam(learning_rate=config["lr"])
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    history = model.fit(X_fit, y_fit, epochs=50, batch_size=16,
                        validation_data=(X_val, y_val), verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    results.append({"Configuration": config["name"], "Learning rate": config["lr"],
                    "Validation accuracy": val_acc, "Validation loss": val_loss})
    print("Validation accuracy:", round(val_acc, 4), "| Validation loss:", round(val_loss, 4))
    if val_acc > best_val_accuracy:
        best_val_accuracy = val_acc
        best_model = model
        best_history = history
        best_config = config

results_df = pd.DataFrame(results)
print("\nHYPERPARAMETER COMPARISON")
print(results_df.to_string(index=False))

plt.figure(figsize=(10, 5))
sns.barplot(data=results_df, x="Configuration", y="Validation accuracy")
plt.title("ANN Hyperparameter Comparison")
plt.ylabel("Validation accuracy")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()

print("\nBEST CONFIGURATION:", best_config["name"])
prob = best_model.predict(X_test, verbose=0).ravel()
y_pred = (prob >= 0.5).astype(int)

print("\nTEST SET EVALUATION")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1-score :", round(f1_score(y_test, y_pred, zero_division=0), 4))
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.title("Breast Cancer Confusion Matrix - Best ANN")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(best_history.history["accuracy"], label="Training")
plt.plot(best_history.history["val_accuracy"], label="Validation")
plt.title("Best ANN Accuracy"); plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(best_history.history["loss"], label="Training")
plt.plot(best_history.history["val_loss"], label="Validation")
plt.title("Best ANN Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.tight_layout()
plt.show()

print("\nSAMPLE TEST PREDICTIONS")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"Actual: {class_names[actual]} | Predicted: {class_names[predicted]}")
