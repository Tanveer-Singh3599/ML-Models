from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_X_y
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np

# Custom predictor class
class BGDRegressor(BaseEstimator, RegressorMixin):
    def __init__(self) -> None:
        self.params_ = None

    def fit(self, X: np.array, y: np.array, eta: float, epochs: int) -> np.array:
        X, y = check_X_y(X, y)
        ones = np.ones(shape=(X.shape[0], 1))
        X = np.concatenate((X, ones), axis=1)
        self. params_ = np.random.random_sample(size=(X.shape[1], 1))

        # Batch Gradient Decent 
        for epoch in range(epochs):
            MSE = (2 / X.shape[0]) * (X.T @ (X @ self.params_ - y.reshape(-1, 1)))
            self.params_ = self.params_ - eta * MSE
        
        return self

    def predict(self, X: np.array) -> np.array:
        ones = np.ones((X.shape[0],1))
        X = np.concatenate((X, ones), axis=1)

        return X @ self.params_

if __name__ == '__main__':
    data = make_regression(
        n_samples=1000,
        n_features=4,
        n_targets=1,
        noise=25
    )
    X, y = data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    reg1 = BGDRegressor()
    reg2 = LinearRegression()

    reg1.fit(X=X_train, y=y_train, eta=0.2, epochs=100)
    y_pred1 = reg1.predict(X=X_test)

    reg2.fit(X=X_train, y=y_train)
    y_pred2 = reg1.predict(X=X_test)

    print(mean_squared_error(y_true=y_test, y_pred=y_pred1))
    print(mean_squared_error(y_true=y_test, y_pred=y_pred2))