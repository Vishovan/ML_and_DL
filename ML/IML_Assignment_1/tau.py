import matplotlib.pyplot as plt
import numpy as np
import util

from lwr import LocallyWeightedLinearRegression


def main(tau_values, train_path, valid_path, test_path, pred_path):
    """

    Args:
        tau_values: List of tau values to try.
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    x_valid, y_valid = util.load_dataset(valid_path, add_intercept=True)
    x_test, y_test = util.load_dataset(test_path, add_intercept=True)

    best_tau = None
    best_mse = None

    for tau in tau_values:
        model = LocallyWeightedLinearRegression(tau)
        model.fit(x_train, y_train)
        pred = model.predict(x_valid)
        mse = np.mean((pred - y_valid) ** 2)
        print('tau = {:.4g}, valid MSE = {:.6f}'.format(tau, mse))

        plt.figure()
        plt.plot(x_train[:, 1], y_train, 'bx', label='train')
        plt.plot(x_valid[:, 1], pred, 'ro', label='valid')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.title('tau = {}'.format(tau))
        plt.savefig('tau_{}.png'.format(tau))
        plt.close()

        if best_mse is None or mse < best_mse:
            best_mse = mse
            best_tau = tau

    print('best tau =', best_tau, 'valid MSE =', best_mse)

    model = LocallyWeightedLinearRegression(best_tau)
    model.fit(x_train, y_train)
    pred_test = model.predict(x_test)
    test_mse = np.mean((pred_test - y_test) ** 2)
    print('test MSE =', test_mse)

    np.savetxt(pred_path, pred_test)

    plt.figure()
    plt.plot(x_train[:, 1], y_train, 'bx', label='train')
    plt.plot(x_test[:, 1], pred_test, 'ro', label='test')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.title('test, tau = {}'.format(best_tau))
    plt.savefig('tau_test.png')
    plt.close()
    # *** END CODE HERE ***


if __name__ == '__main__':
    # шаг по tau, как в условии
    taus = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.1, 0.3, 0.5, 1.0, 5.0]
    main(taus, 'ds_train.csv', 'ds_valid.csv', 'ds_test.csv', 'pred_test.txt')
