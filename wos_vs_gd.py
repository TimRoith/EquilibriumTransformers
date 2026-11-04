#%% Energy of N walk-on-spheres samples vs. PGD started from them, for a random SPD matrix D in d = 20
import os
import numpy as np
import matplotlib.pyplot as plt
from utils import energy, gd, set_style
from wos import sample_wos

np.random.seed(42)
d = 20
Ns = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
A = np.random.randn(d, 2 * d)
D = A @ A.T / (2 * d)  # Wishart, eigenvalues roughly in [0.09, 2.9]

x = sample_wos(D, Ns[-1])
E_wos, E_gd = np.zeros(len(Ns)), np.zeros(len(Ns))
for j, N in enumerate(Ns):
    E_wos[j], E_gd[j] = energy(x[:N], D), energy(gd(x[:N], D), D)
    print(f'N={N:5d}  wos={E_wos[j]:.5f}  gd={E_gd[j]:.5f}', flush=True)

#%%
set_style('grid')
gap = (E_wos - E_gd) / E_gd
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(Ns, E_wos, 'o-', color='#2a78d6', lw=2.5, ms=4, label='WoS')
ax[0].plot(Ns, E_gd, 'o-', color='#eb6834', lw=2.5, ms=4, label='GD')
ax[1].plot(Ns, gap, 'o-', color='#2a78d6', lw=2.5, ms=4)
pp = np.polyfit(np.log(Ns), np.log(gap), 1)
ax[1].plot(Ns, np.exp(pp[1]) / Ns, '--', color='#52514e', lw=2, label='1/N')
ax[0].set(xscale='log', xlabel='N', ylabel='energy')
ax[1].set(xscale='log', yscale='log', xlabel='N',
          ylabel=r'$(\mathbf{E}_{\mathrm{WoS}} - \mathbf{E}_{\mathrm{GD}}) / \mathbf{E}_{\mathrm{GD}}$')
ax[0].legend(); ax[1].legend()
plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/wos_vs_gd.pdf')
