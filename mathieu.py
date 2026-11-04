#%%
import numpy as np
from scipy.linalg import eigh_tridiagonal
import os
import matplotlib.pyplot as plt
from utils import energy, gd, set_style


def exit_density(a, b, eta, lam=1., K=60):
    if a < b:
        return exit_density(b, a, eta - np.pi / 2, lam, K)
    elif np.isclose(a,b):
        return np.ones_like(eta)
    c = np.sqrt(a**2 - b**2)
    xi0 = np.arctanh(b / a)
    q = -lam * c**2 / 4
    off = q * np.ones(K - 1); off[0] *= np.sqrt(2)
    _, A = eigh_tridiagonal((2. * np.arange(K))**2, off)
    A[0] /= np.sqrt(2)  # columns: cosine coefficients of ce_2n, normalised to ||ce_2n||^2 = pi
    k = np.arange(K)
    ce = lambda t: np.cos(2 * np.outer(t, k)) @ A
    Ce = lambda x: np.cosh(2 * k * x) @ A
    coef = ce(np.array([np.pi / 2]))[0] * Ce(0.) / Ce(xi0)
    return ce(eta) @ coef / np.pi

#%%
N = 1000
lam2s = np.linspace(0.1, 2.1, 6)
eta = np.linspace(0, 2 * np.pi, N, endpoint=False)
x = np.stack([np.cos(eta), np.sin(eta)], axis=-1)
dens, ergs = [], []
for lam2 in lam2s:
    D = np.diag([1., lam2])
    w = exit_density(1., lam2, eta)
    w /= w.sum()
    dens.append(w / (eta[1] - eta[0]))  # probability density w.r.t. d eta
    ergs.append((energy(x, D, w), energy(gd(x, D, tau=0.1, steps=500), D)))
    print(f'lambda_2={lam2:.2f}  mathieu={ergs[-1][0]:.6f}  gd={ergs[-1][1]:.6f}')

#%%
set_style('grid')
colors = plt.get_cmap('cividis')(np.linspace(0, 1, len(lam2s)))
os.makedirs('results', exist_ok=True)

fig, ax = plt.subplots(figsize=(5, 3))
for lam2, rho, c in zip(lam2s, dens, colors):
    ax.plot(eta, rho, color=c, lw=2, label=rf'$\lambda_2$={lam2:.2f}')
ax.set(xlabel=r'$\eta$')
ax.legend()
plt.tight_layout()
plt.savefig('results/mathieu.pdf')

fig, ax = plt.subplots(figsize=(5, 3))
for i, (lam2, (e_m, e_gd), c) in enumerate(zip(lam2s, ergs, colors)):
    ax.plot(lam2, e_m, 'o', color=c, label='Mathieu' if i == 0 else None)
    ax.plot(lam2, e_gd, 'x', ms=10, color=c, label='GD' if i == 0 else None)
ax.set(xlabel=r'$\lambda_2$', ylabel='energy')
ax.legend()
plt.tight_layout()
plt.savefig('results/mathieu_energy.pdf')

# %%
