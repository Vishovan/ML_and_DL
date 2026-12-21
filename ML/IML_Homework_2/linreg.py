import numpy as np
import matplotlib.pyplot as plt


def soft(z, lam):
    if z > lam:
        return z - lam
    if z < -lam:
        return z + lam
    return 0.0


def mse(y, pred):
    return np.mean((y - pred) ** 2)


class LinReg:
    def __init__(self, lam=0.0, kind='none'):
        self.lam = lam
        self.kind = kind
        self.theta = None

    def fit(self, X, y):
        n = X.shape[1]
        if self.kind == 'none':
            self.theta = np.linalg.pinv(X.T @ X) @ (X.T @ y)
        elif self.kind == 'l2':
            pen = np.ones(n)
            pen[0] = 0.0
            A = X.T @ X + self.lam * np.diag(pen)
            self.theta = np.linalg.solve(A, X.T @ y)
        else:
            self.theta = self._lasso(X, y)
        return self

    def predict(self, X):
        return X @ self.theta

    def _lasso(self, X, y):
        m, n = X.shape
        theta = np.zeros(n)
        col2 = np.sum(X * X, axis=0)
        for _ in range(500):
            old = theta.copy()
            for j in range(n):
                if col2[j] < 1e-12:
                    theta[j] = 0.0
                    continue
                r = y - X @ theta + X[:, j] * theta[j]
                z = float(X[:, j] @ r)
                if j == 0:
                    theta[j] = z / col2[j]
                else:
                    theta[j] = soft(z, self.lam) / col2[j]
            if np.max(np.abs(theta - old)) < 1e-6:
                break
        return theta


def scale_train(X):
    mu = X[:, 1:].mean(axis=0)
    sd = X[:, 1:].std(axis=0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def scale_apply(X, mu, sd):
    out = X.copy()
    out[:, 1:] = (out[:, 1:] - mu) / sd
    return out


def nz(theta, eps=1e-4):
    idx = np.where(np.abs(theta[1:]) > eps)[0] + 1
    return idx


def pick_lambda(kind, lams, Xtr, ytr, Xva, yva):
    best = None
    rows = []
    for lam in lams:
        model = LinReg(lam, kind).fit(Xtr, ytr)
        err = mse(yva, model.predict(Xva))
        rows.append((lam, err, model.theta.copy()))
        if best is None or err < best[1]:
            best = (lam, err, model.theta.copy())
    return best, rows


def synthetic(rng):
    n_tr, n_va, n_te = 30, 40, 80
    d = 12
    n = n_tr + n_va + n_te
    Z = rng.normal(size=(n, d))
    Z[:, 2] = Z[:, 1] + rng.normal(scale=0.05, size=n)
    beta = np.zeros(d + 1)
    beta[0] = 0.4
    beta[1] = 2.0
    beta[2] = -1.5
    beta[6] = 1.1
    beta[9] = -0.9
    X = np.column_stack([np.ones(n), Z])
    y = X @ beta + rng.normal(scale=0.8, size=n)
    splits = {
        'tr': (X[:n_tr], y[:n_tr]),
        'va': (X[n_tr:n_tr + n_va], y[n_tr:n_tr + n_va]),
        'te': (X[n_tr + n_va:], y[n_tr + n_va:]),
    }
    return splits, beta


def load_csv(path):
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    x = data[:, 0:1]
    y = data[:, 1]
    X = np.column_stack([np.ones(len(y)), x])
    return X, y


def main():
    rng = np.random.default_rng(7)
    splits, beta = synthetic(rng)
    Xtr, ytr = splits['tr']
    Xva, yva = splits['va']
    Xte, yte = splits['te']
    mu, sd = scale_train(Xtr)
    Xtr, Xva, Xte = scale_apply(Xtr, mu, sd), scale_apply(Xva, mu, sd), scale_apply(Xte, mu, sd)

    ols = LinReg(0.0, 'none').fit(Xtr, ytr)
    print('OLS  valid {:.4f}  test {:.4f}  ненулевые {}'.format(
        mse(yva, ols.predict(Xva)), mse(yte, ols.predict(Xte)), nz(ols.theta)))

    z = np.abs(Xtr[:, 1:].T @ ytr)
    lmax = float(np.max(z))
    lams_l1 = np.geomspace(lmax, lmax * 1e-3, 18)
    lams_l2 = np.geomspace(1e-2, 1e3, 18)

    best_l2, path_l2 = pick_lambda('l2', lams_l2, Xtr, ytr, Xva, yva)
    best_l1, path_l1 = pick_lambda('l1', lams_l1, Xtr, ytr, Xva, yva)

    for name, kind, best in (('L2', 'l2', best_l2), ('L1', 'l1', best_l1)):
        lam, _, theta = best
        model = LinReg(lam, kind).fit(Xtr, ytr)
        print('{}  lambda {:.4g}  valid {:.4f}  test {:.4f}  ненулевые {}'.format(
            name, lam, mse(yva, model.predict(Xva)), mse(yte, model.predict(Xte)), nz(theta)))

    print('истинные ненулевые признаки', nz(beta))
    print('theta L1', np.round(best_l1[2], 3))
    print('theta L2', np.round(best_l2[2], 3))
    print('theta OLS', np.round(ols.theta, 3))

    feats = np.arange(1, 13)
    width = 0.25
    plt.figure(figsize=(8, 4))
    plt.bar(feats - width, ols.theta[1:], width, label='OLS')
    plt.bar(feats, best_l2[2][1:], width, label='L2')
    plt.bar(feats + width, best_l1[2][1:], width, label='L1')
    plt.axhline(0, color='black', lw=0.6)
    plt.xlabel('признак')
    plt.ylabel('коэффициент')
    plt.legend()
    plt.tight_layout()
    plt.savefig('coefs.png')
    plt.close()

    plt.figure()
    plt.plot([r[0] for r in path_l2], [r[1] for r in path_l2], 'o-', label='L2')
    plt.plot([r[0] for r in path_l1], [r[1] for r in path_l1], 's-', label='L1')
    plt.xscale('log')
    plt.xlabel('lambda')
    plt.ylabel('MSE valid')
    plt.legend()
    plt.tight_layout()
    plt.savefig('valid_mse.png')
    plt.close()

    # те же модели на ds_*.csv: один признак, штраф просто жмёт наклон к нулю
    base = '../IML_Assignment_1/'
    Xtr, ytr = load_csv(base + 'ds_train.csv')
    Xva, yva = load_csv(base + 'ds_valid.csv')
    Xte, yte = load_csv(base + 'ds_test.csv')
    mu, sd = scale_train(Xtr)
    Xtr, Xva, Xte = scale_apply(Xtr, mu, sd), scale_apply(Xva, mu, sd), scale_apply(Xte, mu, sd)

    ols = LinReg(0.0, 'none').fit(Xtr, ytr)
    print('csv OLS  coef {:.3f}  valid {:.4f}  test {:.4f}'.format(
        ols.theta[1], mse(yva, ols.predict(Xva)), mse(yte, ols.predict(Xte))))

    lmax = abs(float(Xtr[:, 1] @ ytr))
    lams = np.geomspace(max(lmax, 1e-2), max(lmax, 1e-2) * 1e-3, 16)
    # для L2 шкала другая, возьмём тот же по порядку набор пошире
    lams_l2 = np.geomspace(1e-2, 1e4, 16)
    best_l2, path_l2 = pick_lambda('l2', lams_l2, Xtr, ytr, Xva, yva)
    best_l1, path_l1 = pick_lambda('l1', lams, Xtr, ytr, Xva, yva)
    print('csv L2  lambda {:.4g}  coef {:.3f}  valid {:.4f}'.format(
        best_l2[0], best_l2[2][1], best_l2[1]))
    print('csv L1  lambda {:.4g}  coef {:.3f}  valid {:.4f}'.format(
        best_l1[0], best_l1[2][1], best_l1[1]))

    plt.figure()
    plt.plot([r[0] for r in path_l2], [r[2][1] for r in path_l2], 'o-', label='L2')
    plt.plot([r[0] for r in path_l1], [r[2][1] for r in path_l1], 's-', label='L1')
    plt.xscale('log')
    plt.xlabel('lambda')
    plt.ylabel('коэффициент при x')
    plt.legend()
    plt.tight_layout()
    plt.savefig('coef_csv.png')
    plt.close()


if __name__ == '__main__':
    main()
