import numpy as np
from scipy.special import ive, gamma


class Ellipsoid:
    '''The ellipsoid {x : ||D^{-1} x|| < 1} for an invertible (d, d) matrix D. Methods take x of shape (N, d).'''

    def __init__(self, D):
        self.D = np.asarray(D, dtype=float)
        self.Dinv = np.linalg.inv(self.D)
        self.s_min = np.linalg.svd(self.D, compute_uv=False)[-1]

    def distance_bound(self, x):
        '''Lower bound s_min (1 - ||D^{-1} x||) on the distance to the boundary, 0 outside.

        Follows from 1 - ||D^{-1} x|| <= ||D^{-1} (y - x)|| <= ||y - x|| / s_min for y on the boundary.
        '''
        return self.s_min * np.maximum(1 - np.linalg.norm(x @ self.Dinv.T, axis=1), 0)

    def to_sphere(self, x):
        '''The point D^{-1} x radially projected onto the unit sphere.'''
        y = x @ self.Dinv.T
        return y / np.linalg.norm(y, axis=1, keepdims=True)


def survival(r, d, lam):
    '''E[exp(-lam tau)], tau the exit time of X = sqrt(2) B from a ball of radius r, started at its center.'''
    # breaks down for d >~ 200 (z**nu underflows); stable equivalent: 1 / scipy.special.hyp0f1(d / 2, lam * r**2 / 4)
    nu = d / 2 - 1
    z = r * np.sqrt(lam)
    return z**nu * np.exp(-z) / (2**nu * gamma(nu + 1) * ive(nu, z))


def walk(E, M, lam, eps):
    '''M walks on spheres in E, killed at rate lam; returns the end points of the surviving walks.'''
    d = E.D.shape[0]
    x = np.zeros((M, d))
    alive = np.ones(M, dtype=bool)
    running = np.arange(M)
    while len(running) > 0:
        r = (1 - 1e-8) * E.distance_bound(x[running])
        running, r = running[r > eps], r[r > eps]
        killed = np.random.rand(len(running)) > survival(r, d, lam)
        alive[running[killed]] = False
        running, r = running[~killed], r[~killed]
        U = np.random.randn(len(running), d)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        x[running] += r[:, None] * U
    return x[alive]


def sample_wos(D, N, lam=1., eps=1e-6):
    '''N samples of D^{-1} X_tau conditioned on tau < zeta, X = sqrt(2) B, zeta ~ Exp(lam).'''
    E = Ellipsoid(D)
    x = np.zeros((0, D.shape[0]))
    while len(x) < N:
        x = np.concatenate([x, walk(E, N - len(x), lam, eps)])
    return E.to_sphere(x)
