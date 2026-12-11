"""
EXPERIMENT 4: MULTICLASS FLOWER CLASSIFICATION USING ANN
Iris is included with scikit-learn; no separate download is required.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

iris = load_iris(as_frame=True)
X = iris.data
y = iris.target.to_numpy()
class_names = list(iris.target_names)

print("IRIS DATASET DETAILS")
print("Total records:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", list(X.columns))
print("Classes:", class_names)
print("Class counts:\n", pd.Series(y).map(dict(enumerate(class_names))).value_counts())
sample_df = X.copy()
sample_df["species"] = [class_names[i] for i in y]
print("\nFirst 10 records:\n", sample_df.head(10).to_string(index=False))

plt.figure(figsize=(7, 5))
sns.scatterplot(data=sample_df, x="sepal length (cm)", y="sepal width (cm)", hue="species")
plt.title("Iris Sample Data: Sepal Measurements")
plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(16, activation="relu"),
    layers.Dense(12, activation="relu"),
    layers.Dense(3, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=80, batch_size=8,
                    validation_split=0.2, verbose=1)

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print("\nEVALUATION RESULTS")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4))
print("F1-score :", round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4))
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.title("Iris Confusion Matrix")
plt.xlabel("Predicted species")
plt.ylabel("Actual species")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Iris ANN Accuracy"); plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Iris ANN Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.tight_layout()
plt.show()

print("\nSAMPLE FLOWER PREDICTIONS")
for i in range(min(10, len(y_test))):
    print(f"Actual: {class_names[y_test[i]]:10s} | Predicted: {class_names[y_pred[i]]}")
