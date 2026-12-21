import numpy as np


def load_dataset(csv_path, label_col='y', add_intercept=False):
    with open(csv_path, 'r') as f:
        headers = f.readline().strip().split(',')

    x_cols = [i for i in range(len(headers)) if headers[i].startswith('x')]
    y_cols = [i for i in range(len(headers)) if headers[i] == label_col]
    inputs = np.loadtxt(csv_path, delimiter=',', skiprows=1, usecols=x_cols)
    labels = np.loadtxt(csv_path, delimiter=',', skiprows=1, usecols=y_cols)

    if inputs.ndim == 1:
        inputs = np.expand_dims(inputs, -1)

    if add_intercept:
        inputs = np.concatenate([np.ones((inputs.shape[0], 1)), inputs], axis=1)

    return inputs, labels
