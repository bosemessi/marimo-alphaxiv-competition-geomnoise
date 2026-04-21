"""CPU spike — Geometry of Noise (Sahraee-Ardakan et al., arXiv:2602.18428v1).

Three checks: (1) closed-form f*(u) Flow-Matching field on a 2D ring renders,
(2) stability dichotomy plot (DDPM vs EDM vs FM), (3) sub-second grid eval.
Run: uv run --with numpy --with matplotlib python scripts/geometry_of_noise/spike.py
"""
import time
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
N, GRID, TQ = 64, 32, 64
theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
X = np.stack([np.cos(theta), np.sin(theta)], axis=1)                              # (N, 2)

gs = np.linspace(-1.5, 1.5, GRID)
U = np.stack(np.meshgrid(gs, gs, indexing="xy"), axis=-1).reshape(-1, 2)          # (G, 2)
t_grid = np.linspace(0.01, 1.0, TQ)                                               # (T,)


def fm_field(U, X, t_grid):
    """Flow-Matching closed-form f*(u) = ∫ p(t|u) f*_t(u) dt  (Eqs. 33–36)."""
    a, b = 1.0 - t_grid, t_grid                                                   # (T,)
    diff = U[:, None, None, :] - a[None, :, None, None] * X[None, None, :, :]     # (G,T,N,2)
    sqd = (diff ** 2).sum(-1)                                                     # (G,T,N)
    logw = -sqd / (2 * b[None, :, None] ** 2)
    logw -= logw.max(-1, keepdims=True)
    w = np.exp(logw); w /= w.sum(-1, keepdims=True)                               # softmax
    D_star = (w[..., None] * X[None, None, :, :]).sum(-2)                         # (G,T,2)
    # Conditional FM target: f*_t(u) = (d/b) u + (c - d a/b) D*_t(u); c=-1, d=1.
    f_t = (1.0 / b)[None, :, None] * U[:, None, :] + (-1.0 - a / b)[None, :, None] * D_star
    log_p = -sqd / (2 * b[None, :, None] ** 2) - np.log(b)[None, :, None]
    log_p = np.logaddexp.reduce(log_p, axis=-1) - np.log(N)                       # (G,T), log Σ_k N(u; a x_k, b²)
    log_p -= log_p.max(-1, keepdims=True)
    p = np.exp(log_p); p /= np.trapezoid(p, t_grid, axis=-1)[:, None]             # normalize p(t|u)
    return np.trapezoid(p[..., None] * f_t, t_grid, axis=1)                       # (G, 2)


t0 = time.perf_counter()
F = fm_field(U, X, t_grid)
elapsed_ms = (time.perf_counter() - t0) * 1000
print(f"[spike] f*(u) grid eval: {elapsed_ms:.1f} ms  (N={N}, grid={GRID}², T={TQ})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.scatter(X[:, 0], X[:, 1], c="k", s=8, zorder=3)
Uq, Fq = U.reshape(GRID, GRID, 2), F.reshape(GRID, GRID, 2)
ax1.quiver(Uq[..., 0], Uq[..., 1], -Fq[..., 0], -Fq[..., 1], angles="xy", scale=25, width=0.003, alpha=0.7)
ax1.set(title=f"FM f*(u) on 2D ring  ({elapsed_ms:.0f} ms)", aspect="equal", xlim=(-1.5, 1.5), ylim=(-1.5, 1.5))

t = np.linspace(1e-2, 1.0, 200)
ax2.loglog(t, np.ones_like(t), label="FM  |ν|=1  (stable)")
ax2.loglog(t, 1.0 / np.sqrt(t),   label="DDPM  ~1/b(t), b=√t  (unstable)")
ax2.loglog(t, 1.0 / (t ** 2),     label="EDM  ~1/b(t)², b=t  (stable: err decays)")
ax2.set(xlabel="t", ylabel="|ν(t)|", title="Stability gain per parameterization")
ax2.legend(); ax2.grid(alpha=0.3)

out = "artifacts/geometry_of_noise/figures/spike_output.png"
fig.tight_layout(); fig.savefig(out, dpi=120)
print(f"[spike] saved {out}")
print(f"[spike] PASS" if elapsed_ms < 1000 else f"[spike] SLOW ({elapsed_ms:.0f} ms) — investigate before scaffold")
