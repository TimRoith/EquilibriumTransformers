# EquilibriumTransformers

Code for the experiments on minimisers of the interaction energy

$$\mathcal{E}_D(\mu) = \iint e^{x \cdot D y}\, \mathrm{d}\mu(x) \mathrm{d}\mu(y)$$

on the sphere, for a symmetric positive definite matrix $D$. The minimiser is the law of $D^{-1} X_\tau$ conditioned on $\tau < \zeta$. Here $X = \sqrt{2} B$, $\tau$ is the exit time of $X$ from the ellipsoid $D\,\mathbb{B}$, and $\zeta \sim \mathrm{Exp}(1)$.

## Files

| File | Content |
| --- | --- |
| `utils.py` | discrete energy, projected gradient descent (PGD), plot style |
| `wos.py` | walk-on-spheres sampler for the minimiser in any dimension |
| `wos_vs_gd.py` | energy of WoS samples vs. PGD, $d = 20$ → `results/wos_vs_gd.pdf` |
| `mathieu.py` | Mathieu-series density for $d = 2$ and its energy vs. PGD → `results/mathieu.pdf`, `results/mathieu_energy.pdf` |

## Usage

```bash
pip install -r requirements.txt
python wos_vs_gd.py
python mathieu.py
```

## Results

**Walk on spheres.** Energy of $N$ WoS samples and of PGD started from them, for a random SPD matrix $D$ in $d = 20$. The relative gap decays like $1/N$.

![WoS vs. PGD](results/wos_vs_gd.png)

**Mathieu series.** Density of the minimiser with respect to $\mathrm{d}\eta$ at $x = (\cos\eta, \sin\eta)$, for $D = \mathrm{diag}(1, \lambda_2)$, and its energy compared to PGD with $N = 1000$ particles.

|    |    |
|----|----|
| ![Mathieu densities](results/mathieu.png) | ![Mathieu energies](results/mathieu_energy.png) |

## AI usage

Generative AI models were used for assistance with the code within thios repository. 
