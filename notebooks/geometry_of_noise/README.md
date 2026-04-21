# Geometry of Noise — marimo competition entry

Interactive companion to _The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning_ (Sahraee-Ardakan, Delbracio, Milanfar — Google, arXiv:2602.18428v1).

## What this notebook shows

Noise-agnostic ("blind") diffusion models learn a single time-invariant vector field and still generate high-quality samples, despite the marginal energy landscape having infinitely deep potential wells at every data point. The notebook visualizes the geometry behind this — closed-form fields on 2D toys, a stability dichotomy across parameterizations, and a working MNIST demo.

## Section map

1. **The singular landscape** — plot ‖∇E_marg‖ along a line through a data point; state the paradox.
2. **Closed-form f\*(u)** — schedule × parameterization toggles; Eqs. 33–36 on a 2D ring.
3. **Stability badge** — |ν(t)| per parameterization; a custom b(t) = t^k challenge.
4. **Three-term decomposition** — click any u, see Natural Gradient + Transport Correction + Linear Drift arrows (Eq. 14). _Not visualized in the paper._
5. **Dimension ladder** — D ∈ {2, 8, 32, 128} slider reproducing Fig. 5.
6. **2D MLP race** — DDPM-Blind / DDPM-Cond / FM-Blind / FM-Cond on concentric rings; sampler animation.
7. **MNIST payoff** — precomputed FM-Blind checkpoint; CPU sampling.
8. **Custom extensions** — see below.
9. **Takeaways + references.**

## Custom extensions (beyond the paper)

- Three-term decomposition visualizer (§4).
- Custom-schedule stability challenge (§3).
- EqM-Blind added to the 2D race (paper motivates EqM but doesn't train it).
- Intrinsic-dimension fragility probe — vary d (Swiss roll vs sphere vs torus vs line).

## Run

```bash
uv run marimo edit notebooks/geometry_of_noise/notebook.py
```

Feasibility was verified before scaffolding: the closed-form f\*(u) on a 32² grid × 64-point t-quadrature × 64 data points evaluates in ~200 ms vectorized numpy on CPU (see `scripts/geometry_of_noise/spike.py` and `artifacts/geometry_of_noise/figures/spike_output.png`).

## Artifacts shipped

- `artifacts/geometry_of_noise/figures/spike_output.png` — feasibility spike output.
- `artifacts/geometry_of_noise/checkpoints/fm_blind_mnist.pt` — _TODO: train and ship_ (≤1 MB target, trained offline — the notebook's CPU execution path only samples).

## Scope boundary

- **Live CPU path:** closed-form 2D toys, stability plots, 2D MLP training (minutes), MNIST sampling from a shipped checkpoint.
- **Cite-don't-reproduce:** Table 3 FIDs (DDIM w/o t = 40.90, FM w/o t = 2.61, uEDM w/o t = 2.23) — from Sun et al. '25, not our runs.
- **Skip:** CIFAR/SVHN/FMNIST U-Net training; FID computation.
