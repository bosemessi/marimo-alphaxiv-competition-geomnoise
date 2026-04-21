# marimo-alphaxiv-competition-geomnoise

A [marimo](https://marimo.io) notebook submission to the [**marimo × alphaXiv Notebook Competition**](https://marimo.io/pages/events/notebook-competition), bringing the paper _The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning_ (Sahraee-Ardakan, Delbracio, Milanfar — Google, [arXiv:2602.18428](https://arxiv.org/abs/2602.18428)) to life as an interactive, CPU-runnable notebook.

## What's in this notebook

The paper's claim: diffusion models trained **without** an explicit noise-level input ("blind" models) still generate high-quality samples, even though the marginal energy landscape they're approximating has infinitely deep potential wells at every data point. That's counterintuitive — how does a single time-invariant vector field navigate a singular landscape?

This notebook visualizes the geometry behind the answer:

- **§1–§3** — The singular landscape, closed-form f\*(u) on 2D toys, and the stability dichotomy across parameterizations.
- **§4** — Three-term decomposition of f\*(u): Natural Gradient + Transport Correction + Linear Drift (Eq. 14). _Custom extension — not visualized in the paper._
- **§5** — Dimension ladder (D ∈ {2, 8, 32, 128}) reproducing Fig. 5.
- **§6** — Live 2D MLP race: DDPM-Blind vs DDPM-Cond vs FM-Blind vs FM-Cond on concentric rings, with sampler animation.
- **§7** — MNIST payoff: precomputed FM-Blind and FM-Cond U-Net checkpoints, CPU sampling.
- **§8–§9** — Further custom extensions (EqM-Blind in the 2D race, intrinsic-dimension fragility probe) and takeaways.

See [notebooks/geometry_of_noise/README.md](notebooks/geometry_of_noise/README.md) for the full section map and scope boundaries.

## Run it

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/):

```sh
uv run marimo edit notebooks/geometry_of_noise/notebook.py
```

All interactive cells run on CPU. Four shipped checkpoints under `artifacts/geometry_of_noise/checkpoints/` (two tiny 2D MLPs, two MNIST U-Nets — ~5.7 MB combined) were produced offline by the scripts in `scripts/geometry_of_noise/`. The notebook's live path only loads and samples.

## Layout

```
notebooks/geometry_of_noise/notebook.py        # the submission — helpers inline as marimo cells
scripts/geometry_of_noise/
    spike.py                                    # feasibility probe (closed-form f* on 32² grid)
    train_2d_race.py                            # trains fm_blind.pt and fm_cond.pt for §6
    train_mnist.py                              # trains the two MNIST U-Nets for §7
    sample_mnist.py                             # sanity-check sampling from a trained U-Net
artifacts/geometry_of_noise/
    checkpoints/                                # 2× 2D-MLP + 2× MNIST-U-Net, used by §6 and §7
    figures/                                    # spike output + MNIST sample grid
```

## Attribution

- **Paper:** Sahraee-Ardakan, Delbracio, Milanfar (Google, 2026). All theorems and figures cited directly.
- **Implementation:** written from the paper's derivations (Eqs. 14, 33–36) in PyTorch/NumPy. No reference code was consulted during implementation; the closed-form f\*(u) and three-term decomposition follow the paper's algebra directly.
- **Cited, not reproduced:** Table 3 FID numbers (DDIM without t = 40.90, FM without t = 2.61, uEDM without t = 2.23) from Sun et al. 2025.
