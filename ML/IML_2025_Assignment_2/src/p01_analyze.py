import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import p01_lr
import p06_spam
import util

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIG = os.path.join(ROOT, 'figures')
RES = os.path.join(ROOT, 'results')
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def stable_loss(X, Y, theta):
    margins = Y * X.dot(theta)
    return float(np.mean(np.logaddexp(0.0, -margins)))


def stable_grad_norm(X, Y, theta):
    margins = Y * X.dot(theta)
    # sigmoid(-margin) without overflow
    probs = np.empty_like(margins)
    pos = margins >= 0
    probs[pos] = np.exp(-margins[pos]) / (1.0 + np.exp(-margins[pos]))
    neg = ~pos
    e = np.exp(margins[neg])
    probs[neg] = 1.0 / (1.0 + e)
    m = X.shape[0]
    grad = -(1.0 / m) * (X.T.dot(probs * Y))
    return float(np.linalg.norm(grad)), grad


def accuracy(X, Y, theta):
    scores = X.dot(theta)
    pred = np.where(scores >= 0.0, 1.0, -1.0)
    return float(np.mean(pred == Y)), int(np.sum(pred != Y))


def min_margin(X, Y, theta):
    w = theta[1:]
    nw = np.linalg.norm(w)
    functional = float(np.min(Y * X.dot(theta)))
    geometric = functional / nw if nw > 0 else float('nan')
    return functional, geometric


def train(X, Y, lr=10.0, max_iter=200000, schedule=None, lam=0.0, record_every=50):
    m, n = X.shape
    theta = np.zeros(n)
    history = []
    converged = False
    overflow_stop = False
    i = 0
    last_delta = None
    last_code_grad = None
    while i < max_iter:
        i += 1
        prev_theta = theta
        grad = p01_lr.calc_grad(X, Y, theta)
        if lam:
            grad = grad + lam * theta
        step_lr = lr if schedule is None else schedule(i, lr)
        theta = theta - step_lr * grad
        delta = float(np.linalg.norm(prev_theta - theta))
        last_delta = delta
        last_code_grad = float(np.linalg.norm(grad))
        if i == 1 or i % record_every == 0 or delta < 1e-15 or not np.isfinite(delta):
            history.append({
                'iter': i,
                'loss': stable_loss(X, Y, theta),
                'theta_norm': float(np.linalg.norm(theta)),
                'delta': delta,
                'code_grad_norm': last_code_grad,
            })
        if not np.isfinite(delta):
            break
        if delta < 1e-15:
            converged = True
            margins = Y * X.dot(theta)
            overflow_stop = bool(np.max(margins) > 700)
            break
    acc, n_err = accuracy(X, Y, theta)
    sgrad, _ = stable_grad_norm(X, Y, theta)
    f_margin, g_margin = min_margin(X, Y, theta)
    summary = {
        'converged': converged,
        'overflow_stop': overflow_stop,
        'iters': i,
        'hit_max_iter': (not converged) and i >= max_iter,
        'loss': stable_loss(X, Y, theta),
        'theta': theta.tolist(),
        'theta_norm': float(np.linalg.norm(theta)),
        'last_delta': last_delta,
        'last_code_grad_norm': last_code_grad,
        'stable_grad_norm': sgrad,
        'accuracy': acc,
        'n_errors': n_err,
        'functional_margin': f_margin,
        'geometric_margin': g_margin,
        'max_margin': float(np.max(Y * X.dot(theta))),
    }
    return theta, summary, history


def perceptron(X, Y, max_passes=5000):
    theta = np.zeros(X.shape[1])
    updates = 0
    for _ in range(max_passes):
        margins = Y * X.dot(theta)
        wrong = np.where(margins <= 0)[0]
        if len(wrong) == 0:
            f_margin, g_margin = min_margin(X, Y, theta)
            return {
                'separated': True,
                'updates': updates,
                'theta': theta.tolist(),
                'functional_margin': f_margin,
                'geometric_margin': g_margin,
                'n_errors': 0,
            }
        i = int(wrong[0])
        theta = theta + Y[i] * X[i]
        updates += 1
    pred = np.where(X.dot(theta) >= 0, 1.0, -1.0)
    return {
        'separated': False,
        'updates': updates,
        'theta': theta.tolist(),
        'n_errors': int(np.sum(pred != Y)),
        'functional_margin': float(np.min(Y * X.dot(theta))),
    }


def numerical_grad_check(X, Y):
    rng = np.random.default_rng(0)
    thetas = [np.zeros(X.shape[1]), rng.normal(scale=0.5, size=X.shape[1])]
    gaps = []
    eps = 1e-6
    for theta in thetas:
        num = np.zeros_like(theta)
        for j in range(theta.shape[0]):
            e = np.zeros_like(theta)
            e[j] = eps
            num[j] = (stable_loss(X, Y, theta + e) - stable_loss(X, Y, theta - e)) / (2 * eps)
        ana = p01_lr.calc_grad(X, Y, theta)
        gaps.append(float(np.max(np.abs(num - ana))))
    return gaps


def scaled_losses(X, Y, theta):
    rows = []
    for alpha in [1, 2, 5, 10, 50, 100, 500]:
        th = alpha * theta
        rows.append({
            'alpha': alpha,
            'theta_norm': float(np.linalg.norm(th)),
            'loss': stable_loss(X, Y, th),
            'stable_grad_norm': stable_grad_norm(X, Y, th)[0],
            'min_functional_margin': float(np.min(Y * X.dot(th))),
        })
    return rows


def plot_sets(Xa, Ya, theta_a, Xb, Yb, theta_b):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, X, Y, theta, title in (
        (axes[0], Xa, Ya, theta_a, 'Набор A'),
        (axes[1], Xb, Yb, theta_b, 'Набор B'),
    ):
        x1 = X[:, 1]
        x2 = X[:, 2]
        ax.scatter(x1[Y == 1], x2[Y == 1], c='#1f77b4', marker='x', s=28, label='y = 1')
        ax.scatter(x1[Y == -1], x2[Y == -1], c='#2ca02c', marker='o', s=22, label='y = -1')
        xs = np.linspace(min(x1.min(), x2.min()) - 0.05, max(x1.max(), x2.max()) + 0.05, 300)
        if abs(theta[2]) > 1e-12:
            ys = -(theta[0] + theta[1] * xs) / theta[2]
            ax.plot(xs, ys, color='red', linewidth=1.6, label='граница')
        scores = X.dot(theta)
        pred = np.where(scores >= 0.0, 1.0, -1.0)
        wrong = pred != Y
        if np.any(wrong):
            ax.scatter(
                x1[wrong], x2[wrong], facecolors='none', edgecolors='red',
                s=90, linewidths=1.2, label='ошибка',
            )
        ax.set_xlabel('x1')
        ax.set_ylabel('x2')
        ax.set_title(title)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'datasets.pdf'))
    fig.savefig(os.path.join(FIG, 'datasets.png'), dpi=140)
    plt.close(fig)


def plot_curves(hist_a, hist_b):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for hist, name in ((hist_a, 'A'), (hist_b, 'B')):
        it = [h['iter'] for h in hist]
        axes[0].plot(it, [h['loss'] for h in hist], label=name)
        axes[1].plot(it, [h['theta_norm'] for h in hist], label=name)
    axes[0].set_xscale('log')
    axes[0].set_xlabel('итерация')
    axes[0].set_ylabel('потери')
    axes[0].set_title('Функция потерь')
    axes[0].legend()
    axes[1].set_xscale('log')
    axes[1].set_xlabel('итерация')
    axes[1].set_ylabel(r'$\|\theta\|$')
    axes[1].set_title('Норма весов')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'training_curves.pdf'))
    fig.savefig(os.path.join(FIG, 'training_curves.png'), dpi=140)
    plt.close(fig)


def snapshot(history, summary):
    want = {1, 10, 100, 1000, 5000, 10000, 20000, 50000, 100000, summary['iters']}
    rows = []
    seen = set()
    for h in history:
        if h['iter'] in want and h['iter'] not in seen:
            rows.append(h)
            seen.add(h['iter'])
    if summary['iters'] not in seen and history:
        rows.append(history[-1])
    return rows


def run_spam():
    os.chdir(os.path.dirname(__file__))
    train_messages, train_labels = util.load_spam_dataset('../data/ds6_train.tsv')
    val_messages, val_labels = util.load_spam_dataset('../data/ds6_val.tsv')
    test_messages, test_labels = util.load_spam_dataset('../data/ds6_test.tsv')

    dictionary = p06_spam.create_dictionary(train_messages)
    train_matrix = p06_spam.transform_text(train_messages, dictionary)
    val_matrix = p06_spam.transform_text(val_messages, dictionary)
    test_matrix = p06_spam.transform_text(test_messages, dictionary)
    model = p06_spam.fit_naive_bayes_model(train_matrix, train_labels)
    phi_y, phi_spam, phi_ham = model

    def metrics(matrix, labels):
        pred = p06_spam.predict_from_naive_bayes_model(model, matrix)
        tp = int(np.sum((pred == 1) & (labels == 1)))
        fp = int(np.sum((pred == 1) & (labels == 0)))
        tn = int(np.sum((pred == 0) & (labels == 0)))
        fn = int(np.sum((pred == 0) & (labels == 1)))
        return {
            'accuracy': float(np.mean(pred == labels)),
            'n': int(len(labels)),
            'spam': int(np.sum(labels == 1)),
            'ham': int(np.sum(labels == 0)),
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn,
        }

    score = np.log(phi_spam) - np.log(phi_ham)
    inv = {idx: word for word, idx in dictionary.items()}
    order = np.argsort(-score)
    top = []
    spam_mask = train_labels == 1
    ham_mask = train_labels == 0
    for idx in order[:8]:
        idx = int(idx)
        word = inv[idx]
        top.append({
            'word': word,
            'score': float(score[idx]),
            'phi_spam': float(phi_spam[idx]),
            'phi_ham': float(phi_ham[idx]),
            'count_spam': int(train_matrix[spam_mask, idx].sum()),
            'count_ham': int(train_matrix[ham_mask, idx].sum()),
            'docs_spam': int(np.sum(train_matrix[spam_mask, idx] > 0)),
            'docs_ham': int(np.sum(train_matrix[ham_mask, idx] > 0)),
        })

    example = None
    for message, label in zip(train_messages, train_labels):
        if label == 1:
            example = {'label': 'spam', 'message': message, 'words': p06_spam.get_words(message)}
            break

    p06_spam.main()

    return {
        'n_train': int(len(train_messages)),
        'n_val': int(len(val_messages)),
        'n_test': int(len(test_messages)),
        'vocab': int(len(dictionary)),
        'matrix_shape': list(train_matrix.shape),
        'phi_y': float(phi_y),
        'train': metrics(train_matrix, train_labels),
        'val': metrics(val_matrix, val_labels),
        'test': metrics(test_matrix, test_labels),
        'top': top,
        'top5_from_function': p06_spam.get_top_five_naive_bayes_words(model, dictionary),
        'empty_token_in_dict': '' in dictionary,
        'example': example,
        'nnz_frac_train': float(np.mean(train_matrix > 0)),
    }


def main():
    Xa, Ya = util.load_csv(os.path.join(ROOT, 'data/ds1_a.csv'), add_intercept=True)
    Xb, Yb = util.load_csv(os.path.join(ROOT, 'data/ds1_b.csv'), add_intercept=True)

    grad_gaps = {
        'A': numerical_grad_check(Xa, Ya),
        'B': numerical_grad_check(Xb, Yb),
    }

    print('training A', flush=True)
    theta_a, sum_a, hist_a = train(Xa, Ya, lr=10.0, max_iter=500000, record_every=20)
    print('A', sum_a['converged'], sum_a['iters'], sum_a['loss'], flush=True)

    print('training B', flush=True)
    theta_b, sum_b, hist_b = train(Xb, Yb, lr=10.0, max_iter=100000, record_every=20)
    print('B', sum_b['converged'], sum_b['iters'], sum_b['loss'], sum_b['theta_norm'], flush=True)

    perc_a = perceptron(Xa, Ya)
    perc_b = perceptron(Xb, Yb)
    print('perceptron', perc_a['separated'], perc_a.get('n_errors'), perc_b['separated'], perc_b.get('updates'), flush=True)

    scale_source_b = np.array(perc_b['theta']) if perc_b['separated'] else theta_b
    scale_b = scaled_losses(Xb, Yb, scale_source_b)
    scale_source_a = theta_a
    scale_a = scaled_losses(Xa, Ya, scale_source_a / (np.linalg.norm(scale_source_a) + 1e-15))

    plot_sets(Xa, Ya, theta_a, Xb, Yb, theta_b if sum_b['accuracy'] == 1.0 else np.array(perc_b['theta']))
    plot_curves(hist_a, hist_b)

    def lr_schedule(i, lr0):
        return lr0 / float(i ** 2)

    mods = []

    def add_mod(name, X, Y, **kwargs):
        print('mod', name, flush=True)
        _, summary, history = train(X, Y, record_every=200, **kwargs)
        mods.append({
            'name': name,
            'summary': summary,
            'tail': history[-1] if history else None,
            'head': history[0] if history else None,
        })
        print(' ', summary['converged'], summary['iters'], summary['theta_norm'], summary['loss'], summary['n_errors'], flush=True)

    for lr in (1e-16, 1e-4, 0.01, 1.0, 10.0, 100.0):
        add_mod(f'const_lr_{lr}', Xb, Yb, lr=lr, max_iter=40000)

    add_mod('lr_10_over_t2', Xb, Yb, lr=10.0, max_iter=40000, schedule=lr_schedule)

    X_small = Xb.copy()
    X_small[:, 1:] *= 0.1
    add_mod('scale_features_0.1', X_small, Yb, lr=10.0, max_iter=40000)

    X_big = Xb.copy()
    X_big[:, 1:] *= 10.0
    add_mod('scale_features_10', X_big, Yb, lr=10.0, max_iter=40000)

    X_std = Xb.copy()
    mu = X_std[:, 1:].mean(axis=0)
    sigma = X_std[:, 1:].std(axis=0)
    X_std[:, 1:] = (X_std[:, 1:] - mu) / sigma
    add_mod('standardize_features', X_std, Yb, lr=10.0, max_iter=40000)

    for lam in (0.01, 0.1, 1.0):
        add_mod(f'l2_lam_{lam}', Xb, Yb, lr=10.0, max_iter=80000, lam=lam)

    # smaller step if lr=10 diverges with strong L2
    add_mod('l2_lam_0.1_lr_1', Xb, Yb, lr=1.0, max_iter=80000, lam=0.1)

    rng_report = []
    for kind, sigma_noise in (
        ('features', 0.02),
        ('features', 0.05),
        ('features', 0.1),
        ('features', 0.3),
        ('labels', 0.05),
        ('labels', 0.2),
        ('labels', 1.0),
    ):
        for seed in (0, 1):
            rng = np.random.default_rng(seed)
            Xn = Xb.copy()
            Yn = Yb.copy()
            sign_flips = 0
            if kind == 'features':
                Xn[:, 1:] = Xn[:, 1:] + rng.normal(0.0, sigma_noise, size=Xn[:, 1:].shape)
            else:
                noise = rng.normal(0.0, sigma_noise, size=Yn.shape)
                Yn = Yn + noise
                sign_flips = int(np.sum(np.sign(Yn) != Yb))
            name = f'gauss_{kind}_s{sigma_noise}_seed{seed}'
            _, summary, _ = train(Xn, Yn, lr=10.0, max_iter=60000, record_every=500)
            acc_clean, n_err_clean = accuracy(Xb, Yb, np.array(summary['theta']))
            # separability of signed noisy labels, if none are ~0
            signs = np.sign(Yn)
            signs[signs == 0] = 1
            perc = perceptron(Xn, signs)
            row = {
                'name': name,
                'kind': kind,
                'sigma': sigma_noise,
                'seed': seed,
                'sign_flips': sign_flips,
                'converged': summary['converged'],
                'overflow_stop': summary['overflow_stop'],
                'iters': summary['iters'],
                'hit_max_iter': summary['hit_max_iter'],
                'loss': summary['loss'],
                'theta_norm': summary['theta_norm'],
                'stable_grad_norm': summary['stable_grad_norm'],
                'n_errors_on_noisy_objective_labels': summary['n_errors'] if kind == 'features' else None,
                'acc_on_clean_B': acc_clean,
                'errors_on_clean_B': n_err_clean,
                'signed_labels_separated': perc['separated'],
                'perceptron_errors': perc.get('n_errors'),
            }
            rng_report.append(row)
            print(name, row['converged'], row['iters'], 'flips', sign_flips, 'sep', perc['separated'], flush=True)

    # bound for 1/t^2 schedule: rerun short and measure grad at the end already in mods
    gmax = 0.0
    # |prob*y| <= 1, so ||grad|| <= || (1/m) X^T 1_signed || can be bounded by column sums
    m = Xb.shape[0]
    col_bound = np.sum(np.abs(Xb), axis=0) / m
    g_bound = float(np.linalg.norm(col_bound))

    out = {
        'n_a': int(Xa.shape[0]),
        'n_b': int(Xb.shape[0]),
        'class_a': {'pos': int(np.sum(Ya == 1)), 'neg': int(np.sum(Ya == -1))},
        'class_b': {'pos': int(np.sum(Yb == 1)), 'neg': int(np.sum(Yb == -1))},
        'grad_check_max_abs': grad_gaps,
        'A': sum_a,
        'B': sum_b,
        'A_snapshots': snapshot(hist_a, sum_a),
        'B_snapshots': snapshot(hist_b, sum_b),
        'perceptron_A': perc_a,
        'perceptron_B': perc_b,
        'scale_theta_B': scale_b,
        'scale_theta_A_unit': scale_a,
        'grad_l2_bound_B': g_bound,
        'mods': [{k: v for k, v in m.items()} for m in mods],
        'noise': rng_report,
    }

    # drop bulky nothing else
    with open(os.path.join(RES, 'p01.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print('spam', flush=True)
    spam = run_spam()
    with open(os.path.join(RES, 'p06.json'), 'w') as f:
        json.dump(spam, f, indent=2, ensure_ascii=False)
    print('vocab', spam['vocab'], 'test acc', spam['test']['accuracy'])
    print('top5', spam['top5_from_function'])
    print('done')


if __name__ == '__main__':
    main()
