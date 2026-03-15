import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings("ignore")

# =========================
# Load Dataset
# =========================

file_path = '/Users/ertugrul/PycharmProjects/SpecialTopics/data.csv'
data = pd.read_csv(file_path)

print(data.head())

# =========================
# Data Cleaning
# =========================

data.drop(columns=['street','city','date','statezip','country'], inplace=True)

print(data.info())
print(data.describe())

# =========================
# Correlation Heatmap
# =========================

plt.figure(figsize=(12,6))
sns.heatmap(data.corr(), vmin=-1, vmax=1, annot=True, linewidths=2, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# =========================
# Feature vs Price Scatter Plot
# =========================

plt.figure(figsize=(8,6))
sns.scatterplot(x=data["sqft_living"], y=data["price"])
plt.title("Living Area vs House Price")
plt.xlabel("sqft_living")
plt.ylabel("Price")
plt.show()

# =========================
# Prepare Data
# =========================

X = data.drop(columns=['price'])
y = data['price']

X = X.values
y = y.values

# =========================
# Train Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=777
)

print(f'X_train: {X_train.shape}, X_test: {X_test.shape}')
print(f'y_train: {y_train.shape}, y_test: {y_test.shape}')

# =========================
# Linear Regression Model
# =========================

reg = LinearRegression()
reg.fit(X_train, y_train)

# =========================
# Prediction
# =========================

y_pred = reg.predict(X_test)

# =========================
# Evaluation Metrics
# =========================

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("RMSE:", rmse)
print("R² Score:", r2)

# =========================
# Actual vs Predicted Plot
# =========================

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()