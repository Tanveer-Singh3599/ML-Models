from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_X_y
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import numpy as np

"""

Schocastic Gradient Descent is an optimization algorithm, which minimize cost function (Mean Squared Error). It works by calculating gradient of function MSE, then instead of find MSE of all training instances it take only one training instance Then gradually decrease the learning rate by using learning schedule, so the function will settle down around minima.

"""

class SGDRegressor(BaseEstimator, RegressorMixin):
    """Base constructor, initialize the parameter array which stores model parameters and bias of dataset."""
    def __init__(self, epochs=5000, eta=0.001, alpha=0.001):
        self.epochs = epochs
        self.eta = eta
        self.alpha = alpha
        self.params_ = None

    def fit(self, X, y):
        X, y = check_X_y(X=X, y=y)
        ones = np.ones(shape=(X.shape[0], 1))
        X = np.concatenate((X, ones), axis=1)
        self.params_ = np.random.random((X.shape[1], 1)) #Initializing model parameters randomly.

        """Applying the gradient descent loop."""
        for epoch in range(1, self.epochs+1):
            """Getting new random training instance from the dataset everytime."""

            random_val = np.random.randint(X.shape[0])
            random_row_X = np.array([X[random_val]])
            random_row_y = np.array([y[random_val]])

            MSE = (random_row_X.T @ (random_row_X @ self.params_ - random_row_y.reshape(-1, 1)))
            self.params_ = self.params_ - self.eta * MSE

            """"Modifying learning rate by implementing learning schedule."""
            self.eta = self.eta / (1 + self.alpha * epoch)
        
        return self



    def predict(self, X):
        """"Modifying X to get predictions."""

        ones = np.ones(shape=(X.shape[0], 1))
        X = np.concatenate((X, ones), axis=1)

        """Predicting results using model parameters."""
        result = X @ self.params_
        return result

data = make_regression(
        n_samples=5000,
        n_features=5,
        n_targets=1,
        noise=25,
        random_state=42
    )


if __name__ == '__main__':
    
    X, y = data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    reg = SGDRegressor(epochs=5000, eta=0.1, alpha=0.0001)
    reg2 = LinearRegression()

    reg.fit(X=X_train, y=y_train)
    reg2.fit(X=X_train, y=y_train)

    y_pred1 = reg.predict(X=X_test)
    y_pred2 = reg2.predict(X=X_test)

    print(r2_score(
        y_pred=y_pred1,
        y_true=y_test
    ))
    print(r2_score(
        y_pred=y_pred2,
        y_true=y_test
    ))