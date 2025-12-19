# --------------------------------------------
# Crop Yield Prediction using Temperature
# Registration Number: 25RP18644
# --------------------------------------------

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------
# 1. Load Dataset
# --------------------------------------------
data = pd.read_csv(r"C:\Users\MOISES\Downloads\25RP18644.csv")

print("First 5 rows of the dataset:")
print(data.head())

# --------------------------------------------
# 2. Explore Data
# --------------------------------------------

# Temperature statistics
min_temp = data['Temperature'].min()
max_temp = data['Temperature'].max()

print("\nLowest Temperature:", min_temp)
print("Highest Temperature:", max_temp)

# Crop Yield statistics
min_yield = data['Crop_Yield'].min()
max_yield = data['Crop_Yield'].max()

print("\nLowest Crop Yield:", min_yield)
print("Highest Crop Yield:", max_yield)

# --------------------------------------------
# 3. Separate Features and Target
# --------------------------------------------
X = data[['Temperature']]   # Feature
y = data['Crop_Yield']      # Target

# --------------------------------------------
# 4. Split Dataset (80% Train, 20% Test)
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------
# 5. Train Models
# --------------------------------------------

# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Random Forest Regressor
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)

# --------------------------------------------
# 6. Evaluate Models
# --------------------------------------------

# Predictions
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

print("\nLinear Regression Performance")
print("MAE:", mean_absolute_error(y_test, lr_pred))
print("MSE:", mean_squared_error(y_test, lr_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))
print("R²:", r2_score(y_test, lr_pred))

print("\nRandom Forest Performance")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("MSE:", mean_squared_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R²:", r2_score(y_test, rf_pred))

# --------------------------------------------
# 7. Save Best-Performing Model
# --------------------------------------------
joblib.dump(lr_model, "25RP18644.pkl")
print("\nBest-performing model saved as 25RP18644.pkl")

# --------------------------------------------
# 8. Visualization
# --------------------------------------------
plt.figure()
plt.scatter(X_train, y_train, label="Training Data")
plt.scatter(X_test, y_test, label="Testing Data")
plt.plot(X_test, lr_pred, label="Regression Line")
plt.xlabel("Temperature")
plt.ylabel("Crop Yield")
plt.legend()
plt.title("Crop Yield vs Temperature")
plt.show()
