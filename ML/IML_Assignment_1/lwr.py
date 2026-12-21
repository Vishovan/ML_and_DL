import matplotlib.pyplot as plt
import numpy as np
import util

from linear_model import LinearModel


def main(tau, train_path, eval_path):
    """

    Args:
        tau: Bandwidth parameter for LWR.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    model = LocallyWeightedLinearRegression(tau)
    model.fit(x_train, y_train)

    x_eval, y_eval = util.load_dataset(eval_path, add_intercept=True)
    y_pred = model.predict(x_eval)

    mse = np.mean((y_pred - y_eval) ** 2)
    print('tau =', tau, 'valid MSE =', mse)

    plt.figure()
    plt.plot(x_train[:, 1], y_train, 'bx', label='train')
    plt.plot(x_eval[:, 1], y_pred, 'ro', label='valid')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.title('LWR, tau = {}'.format(tau))
    plt.savefig('lwr_valid.png')
    plt.close()
    # *** END CODE HERE ***


class LocallyWeightedLinearRegression(LinearModel):
    """Locally Weighted Regression (LWR).

    Example usage:
        > clf = LocallyWeightedLinearRegression(tau)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, tau):
        super(LocallyWeightedLinearRegression, self).__init__()
        self.tau = tau
        self.x = None
        self.y = None

    def fit(self, x, y):
        """Fit LWR by saving the training set.

        """
        # *** START CODE HERE ***
        self.x = x
        self.y = y
        # *** END CODE HERE ***

    def predict(self, x):
        """Make predictions given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        m = x.shape[0]
        y_hat = np.zeros(m)

        for i in range(m):
            # вес точки зависит от расстояния до запроса
            d2 = np.sum((self.x - x[i]) ** 2, axis=1)
            w = np.exp(-d2 / (2 * self.tau ** 2))

            xw = self.x * w[:, None]
            # theta = (X^T W X)^{-1} X^T W y
            theta = np.linalg.pinv(xw.T @ self.x) @ (xw.T @ self.y)
            y_hat[i] = np.dot(x[i], theta)

        return y_hat
        # *** END CODE HERE ***


if __name__ == '__main__':
    main(0.5, 'ds_train.csv', 'ds_valid.csv')
