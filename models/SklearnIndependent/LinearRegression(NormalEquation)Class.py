import numpy as np
import matplotlib.pyplot as plt

"""
Base class for linear regression.


"""

class linearRegression:
    def __init__(self, modelParams: np.ndarray = None, predictedValue: np.ndarray = None):
        self.modelParams = modelParams
        self.predictedValue = predictedValue

    """
    Base model methods fit and predict.
    .fit() method takes featues and labels as inputs and return an model parameter vector which will be used for prediction.
    modelParams = (X^T.X)^T .X^T.y

    .predict() method takes an array with all features and return prediction as float value.
    """

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        ones = np.ones((X_train.shape[0], 1))
        X_train = np.concatenate((ones, X_train), axis=1)

        self.modelParams = (np.linalg.inv(X_train.T @ X_train) @ X_train.T) @ y_train
        print("Model Trained!")

    def predict(self, X_predict: np.ndarray) -> np.ndarray:
        ones = np.ones((X_predict.shape[0], 1))
        X_predict = np.concatenate((ones, X_predict), axis=1)

        if self.modelParams is not None:
            self.predictedValue = X_predict @ self.modelParams
            return self.predictedValue
        
        else:
            print("Error: Please train model first using .fit() method before making any predictions.")
    
    """
    Testing methods errorIndependence and multicol.
    Use to test regression assumption and is the model statistically correct.
    """

    def _errorIndependence(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        pValues = self.predict(X_train)
        self.residuals = (y_train - pValues)

        plt.scatter(pValues, self.residuals)
        plt.xlabel("Predicted values")
        plt.ylabel("Residuals")
        plt.show()

    def _multiCol(self,X_train: np.ndarray, y_train: np.ndarray):
        r2 = self._R2score(y_train, X_train)
        self.tolerence = 1 - r2

        if self.tolerence < 0.1:
            print(f"Tolerence is {self.tolerence} which is less than 0.1. Severe multicollinearity alert.")
        else:
            print(f"Tolerence is {self.tolerence}")

    """
    Performance metrics.
    In this class, performace metrics are categorised into 2 categories. Cost funtions and Goodness of fit functions.
    """

    # Cost functions.

    def _MSE(self, X_train: np.ndarray, y_train: np.ndarray):
        pValues = self.predict(X_train)
        self.n = y_train.shape[0]
        mse = np.sum(np.square(y_train - pValues)) / self.n

        return mse
    
    # Goodness of fit functions.

    def _R2score(self, X_train: np.ndarray, y_train: np.ndarray):
        y_predicted = self.predict(X_train)
        SST = np.sum(np.square(y_train - np.mean(y_train)))
        SSE = np.sum(np.square(y_train - y_predicted))

        R2score = 1 - (SSE / SST)

        return R2score
    
    def _R2adjusted(self, X_train: np.ndarray, y_train: np.ndarray):
        r2 = self._R2score(y_train, X_train)
        n = y_train.shape[0]
        k = X_train.shape[1] - 1

        R2adjusted = 1 - ((1 - r2) * (n - 1)) / (n - k - 1)

        return R2adjusted
