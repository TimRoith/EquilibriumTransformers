import numpy as np
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401, registers the 'science' styles


def energy(x, D, w=None):
    '''E_D(mu) = sum_ij w_i w_j exp(x_i . D x_j) for mu = sum_i w_i delta_{x_i}, uniform weights by default.'''
    w = np.full(len(x), 1 / len(x)) if w is None else w
    return w @ np.exp(x @ D @ x.T) @ w


def gd(x, D, tau=0.007, steps=1000):
    '''Projected gradient descent (PGD) on the sphere for the particle energy E_D((1/N) sum_i delta_{x_i}).'''
    z = x / np.linalg.norm(x, axis=1, keepdims=True)
    for _ in range(steps):
        z -= (tau / len(z)) * np.exp(z @ D @ z.T) @ z @ D.T
        z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z


def set_style(*styles):
    # mathtext with Computer Modern instead of a LaTeX call, so the figures build without a TeX installation
    plt.style.use(['science', *styles, 'no-latex'])
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                         'axes.formatter.use_mathtext': True})
