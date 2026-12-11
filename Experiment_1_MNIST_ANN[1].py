"""
EXPERIMENT 1: HANDWRITTEN DIGIT RECOGNITION USING ANN
Put the four original .gz MNIST files in a folder named MNIST_Dataset
beside this script. Do not unzip them.
"""
import gzip, struct
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers
import os

DATA_DIR = "MNIST_Dataset"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz"
}

def read_images(path):
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError("Invalid MNIST image file: " + path)
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(count, rows, cols)

def read_labels(path):
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError("Invalid MNIST label file: " + path)
        return np.frombuffer(f.read(), dtype=np.uint8)

paths = {k: os.path.join(DATA_DIR, v) for k, v in FILES.items()}
for p in paths.values():
    if not os.path.exists(p):
        raise FileNotFoundError("Missing file: " + p + ". Check the MNIST_Dataset folder.")

x_train = read_images(paths["train_images"])
y_train = read_labels(paths["train_labels"])
x_test = read_images(paths["test_images"])
y_test = read_labels(paths["test_labels"])

print("MNIST DATASET DETAILS")
print("Training images:", len(x_train))
print("Testing images :", len(x_test))
print("Image dimensions:", x_train.shape[1], "x", x_train.shape[2])
print("Number of classes:", len(np.unique(y_train)))
print("Classes:", np.unique(y_train))
print("Training image array:", x_train.shape)
print("Testing image array :", x_test.shape)

plt.figure(figsize=(12, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title("Label: " + str(y_train[i]))
    plt.axis("off")
plt.suptitle("MNIST Sample Handwritten Images")
plt.tight_layout()
plt.show()

# Normalize pixels and flatten each 28x28 image into 784 inputs.
x_train = x_train.astype("float32").reshape(-1, 784) / 255.0
x_test = x_test.astype("float32").reshape(-1, 784) / 255.0

model = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(x_train, y_train, epochs=10, batch_size=128,
                    validation_split=0.1, verbose=1)

test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
y_prob = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print("\nTEST LOSS:", round(test_loss, 4))
print("TEST ACCURACY:", round(accuracy_score(y_test, y_pred), 4))
print("PRECISION:", round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4))
print("RECALL:", round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4))
print("F1 SCORE:", round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4))
print("\nClassification report:\n", classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("MNIST Confusion Matrix")
plt.xlabel("Predicted digit")
plt.ylabel("Actual digit")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("MNIST Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("MNIST Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(read_images(paths["test_images"])[i], cmap="gray")
    plt.title(f"True:{y_test[i]} Pred:{y_pred[i]}")
    plt.axis("off")
plt.suptitle("MNIST Sample Predictions")
plt.tight_layout()
plt.show()
