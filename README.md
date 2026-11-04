# EquilibriumTransformers

Code for the experiments on minimisers of the interaction energy

$$\mathcal{E}_D(\mu) = \iint e^{x \cdot D y}\, \mathrm{d}\mu(x)\, \mathrm{d}\mu(y)$$

on the sphere, for a symmetric positive definite matrix $D$. The minimiser is the law of $D^{-1} X_\tau$ conditioned on $\tau < \zeta$. Here $X = \sqrt{2} B$, $\tau$ is the exit time of $X$ from the ellipsoid $D\,\mathbb{B}$, and $\zeta \sim \mathrm{Exp}(1)$.

## Files

| File | Content |
| --- | --- |
| `energy.py` | discrete energy, projected gradient descent (PGD), plot style |
| `wos.py` | walk-on-spheres sampler for the minimiser in any dimension |
| `mathieu.py` | Mathieu-series density of the minimiser for $d = 2$ |
| `wos_path.py` | Brownian path with its walk-on-spheres embedding → `results/wos_path.pdf` |
| `wos_vs_gd.py` | energy of WoS samples vs. PGD, $d = 20$ → `results/wos_vs_gd.pdf` |
| `mathieu_density.py` | Mathieu densities and energies vs. PGD → `results/mathieu.pdf`, `results/mathieu_energy.pdf` |

## Usage

```bash
pip install -r requirements.txt
python wos_path.py
python wos_vs_gd.py
python mathieu_density.py
```
