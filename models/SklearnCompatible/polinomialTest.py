import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

def polinomial_dataset(n_features: int) -> np.array:
    X = np.random.rand(n_features, 1)
    y =  (X ** 2)*20.947 + X*5.3380 + 7.87839 + np.random.rand(n_features, 1)*9.9087

    return X, y

if __name__ == '__main__':
    X, y = polinomial_dataset(n_features=500)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    reg1 = LinearRegression()
    reg1.fit(X_train, y_train)
    y_pred1 = reg1.predict(X_test)

    pf = PolynomialFeatures(degree=2, include_bias=True)
    X_train_poly = pf.fit_transform(X_train)
    X_test_poly = pf.transform(X_test)

    reg2 = LinearRegression()
    reg2.fit(X_train_poly, y_train)
    y_pred2 = reg2.predict(X_test_poly)

    # print(reg1.coef_)
    # print(reg1.intercept_)
    # print(reg2.coef_)
    # print(reg2.intercept_)


    # Sort X_test for plotting
    sort_idx = X_test[:, 0].argsort() # argsort() return the indeces in order that would make array sorted.
    X_test_sorted = X_test[sort_idx]
    y_pred2_sorted = y_pred2[sort_idx]

    plt.scatter(X_test, y_test, label="Actual data")
    plt.plot(X_test_sorted, y_pred2_sorted, color='red', label="Polynomial fit")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("Polynomial Regression vs Actual Data")
    plt.legend()
    plt.show()