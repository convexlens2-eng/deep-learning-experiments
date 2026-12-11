"""
EXPERIMENT 2: SMS SPAM CLASSIFICATION USING ANN
Download/extract the UCI SMS Spam Collection. Put the file named
SMSSpamCollection (tab-separated label and message) in SMS_Dataset/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

os.makedirs("outputs", exist_ok=True)
DATA_PATH = os.path.join("SMS_Dataset", "SMSSpamCollection")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Place the extracted UCI file 'SMSSpamCollection' inside SMS_Dataset/.")

df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "message"], encoding="latin-1")
df = df.dropna()
df["label"] = df["label"].str.strip().str.lower()
df = df[df["label"].isin(["ham", "spam"])].copy()
df["target"] = df["label"].map({"ham": 0, "spam": 1})

print("SMS SPAM DATASET DETAILS")
print("Total messages:", len(df))
print("Number of columns:", 2)
print("Class counts:\n", df["label"].value_counts())
print("\nFirst 10 records:\n", df[["label", "message"]].head(10).to_string(index=False))

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="label", order=["ham", "spam"])
plt.title("SMS Message Class Distribution")
plt.xlabel("Message class")
plt.ylabel("Number of messages")
plt.tight_layout()
plt.show()

# Split first to prevent information leakage; fit TF-IDF on training text only.
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["message"], df["target"], test_size=0.2, random_state=42, stratify=df["target"])
vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
X_train = vectorizer.fit_transform(X_train_text).toarray()
X_test = vectorizer.transform(X_test_text).toarray()
y_train = np.asarray(y_train)
y_test = np.asarray(y_test)

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=10, batch_size=32,
                    validation_split=0.2, verbose=1)

prob = model.predict(X_test, verbose=0).ravel()
y_pred = (prob >= 0.5).astype(int)
names = ["Ham", "Spam"]
print("\nEVALUATION RESULTS")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1-score :", round(f1_score(y_test, y_pred, zero_division=0), 4))
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=names, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names)
plt.title("SMS Spam Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("SMS ANN Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("SMS ANN Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.tight_layout()
plt.show()

print("\nSAMPLE TEST MESSAGE PREDICTIONS")
for message, actual, predicted in zip(X_test_text.iloc[:10], y_test[:10], y_pred[:10]):
    print(f"Actual: {names[actual]:4s} | Predicted: {names[predicted]:4s} | {message[:100]}")
