from linearRegression import linearRegression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Generating synthetic dataset

X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)
test = np.array([[X.min()],[X.max()]])

# plt.figure(figsize=(12, 7))
# plt.scatter(X, y)
# plt.show()

regressor = linearRegression()

regressor.fit(X, y)

params = regressor.modelParams
print(f"Model parameters are: {params}")

results = regressor.predict(test)
print(f"Results for random test data is {results}")

regressor._errorIndependence(X, y)

# rmse = np.sqrt(regressor._MSE(X, y))
# print(f"root mean square error of our regressor is {rmse}")

# regressor._multiCol(X, y)

# r2score = regressor._R2score(X, y)
# print(f"R2 score of model is {r2score}")

plt.plot(test, results)
plt.scatter(X, y)
plt.show()