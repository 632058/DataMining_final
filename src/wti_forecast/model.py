import numpy as np
from scipy.linalg import eigh


def standardize(train, test):
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return (train - center) / scale, (test - center) / scale


def graph_features(train_mean, test_mean):
    train, test = standardize(train_mean, test_mean)
    last = train.shape[1] - 1
    _, basis = eigh(train.T @ train, subset_by_index=(last, last))
    pc1 = basis[:, 0]
    train_features = np.column_stack((train @ pc1, np.linalg.norm(train_mean, axis=1)))
    test_features = np.array([test @ pc1, np.linalg.norm(test_mean)])
    return standardize(train_features, test_features)


def ridge_forecast(train, target_log, test):
    center = train.mean(axis=0)
    intercept = target_log.mean()
    centered = train - center
    beta = np.linalg.solve(
        centered.T @ centered + np.eye(train.shape[1]),
        centered.T @ (target_log - intercept),
    )
    return float(np.exp(intercept + (test - center) @ beta))
