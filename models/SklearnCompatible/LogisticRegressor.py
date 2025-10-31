import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.base import BaseEstimator, ClassifierMixin

binary_classification_dataset = make_classification(
    n_samples=500,
    n_features=4,
    n_classes=2,
)


"""
    Using Batch gradient ascent to increase Likelihood (probabilistic interpretation) of self.params_.

    self.params_ = self.params_ + eta * gradient(L(self.params_))
    where, L(self.params_) is P(y | x ; self.params_) need to be maximised. adding gradient just means assending to get maximum value of parameters.

    gradient(L(self.params_)) = (y_true - y_pred) * X
    
"""

class logistic_regression(BaseEstimator, ClassifierMixin):
    def __init__(self, epochs=1000, eta=0.1, threshold=0.5):
        self.params_ = None
        self.epochs = epochs
        self.eta = eta
        self.threshold = threshold

    # Creating hypothesis function (sigmoid function).
    def sigmoid(self, params, X):
        z = X @ params
        return 1 / (1 + np.exp(-z))
    
    # Gradient(L(self.params_)).
    def gradient(self, y_true, y_pred, X):
        return np.transpose(X) @ (y_true - y_pred)
    
    # Adding bias column.
    def add_bias(self, X):
        ones = np.ones(shape=(X.shape[0], 1))
        return np.concatenate((X, ones), axis=1)

    def fit(self, X, y):
        # Adding one column in features for bias term.
        X_updated = self.add_bias(X=X)
        y = y.reshape(-1, 1)

        # Generating random self.params_
        self.params_ = np.random.random((X_updated.shape[1], 1))

        # Gradient ascent loop.
        for epoch in range(self.epochs):
            # Putiing y in hypothesis function.
            h_theta = self.sigmoid(params=self.params_, X=X_updated)

            # Calculating gradient.
            gradient = self.gradient(y_pred=h_theta, y_true=y, X=X_updated)

            # Getting gradient and updating parameters.
            self.params_ = self.params_ + self.eta * gradient

        return self

    def predict(self, X):
        X_updated = self.add_bias(X=X)
        # Putting given value of feature set in sigmoid function.
        values = self.sigmoid(X=X_updated, params=self.params_)

        values = values.flatten()

        return (values >= self.threshold).astype(int)



if __name__ == '__main__':
    reg_sk = LogisticRegression()
    reg_custom = logistic_regression()
    
    X, y = binary_classification_dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    reg_sk.fit(X=X_train, y=y_train)
    y_pred = reg_sk.predict(X=X_test)

    reg_custom.fit(X=X_train, y=y_train)
    y_pred2 = reg_custom.predict(X=X_test)

    matrix = confusion_matrix(y_pred=y_pred2, y_true=y_test)

    print(matrix)