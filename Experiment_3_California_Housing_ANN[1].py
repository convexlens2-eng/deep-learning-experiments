"""
EXPERIMENT 3: HOUSE PRICE PREDICTION USING ANN
Uses scikit-learn's California Housing dataset. On first run, sklearn may
download the dataset if it is not already cached.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras import layers

housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target

print("CALIFORNIA HOUSING DATASET DETAILS")
print("Total records:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", list(X.columns))
print("Target:", housing.target_names)
print("\nFirst 10 records:\n", X.head(10).to_string())
print("\nDataset statistics:\n", X.describe())

plt.figure(figsize=(7, 5))
plt.scatter(X["MedInc"], y, alpha=0.3)
plt.title("Median Income vs House Value")
plt.xlabel("Median income")
plt.ylabel("Median house value (units of $100,000)")
plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear")
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
history = model.fit(X_train, y_train, epochs=50, batch_size=32,
                    validation_split=0.2, verbose=1)

y_pred = model.predict(X_test, verbose=0).ravel()
mse = mean_squared_error(y_test, y_pred)
print("\nREGRESSION RESULTS")
print("MAE :", round(mean_absolute_error(y_test, y_pred), 4))
print("MSE :", round(mse, 4))
print("RMSE:", round(np.sqrt(mse), 4))
print("R2  :", round(r2_score(y_test, y_pred), 4))

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.35)
low = min(float(np.min(y_test)), float(np.min(y_pred)))
high = max(float(np.max(y_test)), float(np.max(y_pred)))
plt.plot([low, high], [low, high], "r--")
plt.title("Actual vs Predicted House Values")
plt.xlabel("Actual value")
plt.ylabel("Predicted value")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.title("Housing ANN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.legend()
plt.tight_layout()
plt.show()

print("\nSAMPLE PREDICTIONS (first 10 test records)")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"Actual: {actual:.3f} | Predicted: {predicted:.3f}")
