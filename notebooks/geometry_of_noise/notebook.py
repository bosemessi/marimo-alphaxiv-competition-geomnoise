"""Geometry of Noise — marimo competition submission.

Paper: Sahraee-Ardakan, Delbracio, Milanfar (Google), arXiv:2602.18428v1.
Run:   uv run marimo edit notebooks/geometry_of_noise/notebook.py
"""

import marimo

__generated_with = "0.23.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt

    return np, plt


@app.cell
def _():
    import tempfile
    import urllib.request
    from pathlib import Path

    _REPO_RAW = "https://raw.githubusercontent.com/bosemessi/marimo-alphaxiv-competition-geomnoise/main"
    _CACHE_DIR = Path(tempfile.gettempdir()) / "geomnoise_assets"

    def asset(rel_path):
        for _base in (Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent):
            _p = _base / rel_path
            if _p.is_file():
                return str(_p)
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _dst = _CACHE_DIR / rel_path
        _dst.parent.mkdir(parents=True, exist_ok=True)
        if not _dst.is_file():
            urllib.request.urlretrieve(f"{_REPO_RAW}/{rel_path}", _dst)
        return str(_dst)

    return (asset,)


@app.cell
def _(np):
    # Helpers — closed-form expressions from Sahraee-Ardakan et al. (arXiv:2602.18428v1).
    # All functions operate on a finite dataset X = {x_k}, k=1..N, with uniform
    # prior and the unified affine schedule u_t = a(t) x + b(t) eps. Shape
    # convention: U in (G, D), X in (N, D), time arrays in (T,). Broadcasts to
    # (G, T, ...) as needed. Equations refer to the paper.

    def ring_2d(n=64):
        """N points uniformly on the unit circle in R²."""
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.stack([np.cos(theta), np.sin(theta)], axis=1)

    def ring_embedded(n, D, seed=0):
        """2D unit ring lifted to R^D by a random orthonormal projection.

        Returns (X_D, P) where X_D ∈ R^{n×D} and P ∈ R^{D×2} has P^T P = I.
        Distances are preserved: ‖u_D − x_D‖ = ‖u_2 − x_2‖ when both are
        mapped by the same P. The paper uses this construction to study
        concentration of p(t|u) as ambient dimension grows (§7.2, Fig. 5).
        """
        rng = np.random.default_rng(seed)
        X_2d = ring_2d(n)
        A = rng.standard_normal((D, 2))
        P, _ = np.linalg.qr(A)
        return X_2d @ P.T, P

    def d_ball_embedded(n, d, D, seed=0):
        """n points from a uniform d-dim unit ball, embedded in R^D.

        For fixed D, sweeping d probes the paper's App. B claim that
        posterior concentration depends on the **gap** D − d, not D alone.
        When d is small the posterior p(t|u) sharpens; when d approaches D
        the gap shrinks and concentration fails.
        """
        rng = np.random.default_rng(seed)
        # uniform in d-dim ball: unit sphere × u^{1/d}
        g = rng.standard_normal((n, d))
        g /= np.linalg.norm(g, axis=-1, keepdims=True)
        r = rng.uniform(0.0, 1.0, n) ** (1.0 / d)
        X_d = g * r[:, None]
        # random orthonormal projection to R^D
        A = rng.standard_normal((D, d))
        P, _ = np.linalg.qr(A)
        return X_d @ P.T, P

    # --- schedules (forward noising): each returns (a(t), b(t)) ---

    def fm_schedule(t):
        """Flow Matching: u_t = (1-t) x + t eps."""
        t = np.asarray(t, dtype=float)
        return 1.0 - t, t

    def vp_schedule(t):
        """DDPM / Variance-Preserving: u_t = √(1-t) x + √t eps."""
        t = np.asarray(t, dtype=float)
        return np.sqrt(1.0 - t), np.sqrt(t)

    def edm_schedule(t):
        """EDM-like / Variance-Exploding: u_t = x + t eps."""
        t = np.asarray(t, dtype=float)
        return np.ones_like(t), t

    # --- parameterizations (network target): each returns (c(t), d(t)) ---

    def param_v(t):
        """Velocity: target = eps - x  → c=-1, d=1."""
        t = np.asarray(t, dtype=float)
        ones = np.ones_like(t)
        return -ones, ones

    def param_eps(t):
        """Noise-prediction (DDPM style): target = eps  → c=0, d=1."""
        t = np.asarray(t, dtype=float)
        return np.zeros_like(t), np.ones_like(t)

    def param_x(t):
        """Signal-prediction (EDM style): target = x  → c=1, d=0."""
        t = np.asarray(t, dtype=float)
        return np.ones_like(t), np.zeros_like(t)

    # --- core computations ---

    def _sq_dist(U, X, a):
        diff = U[:, None, None, :] - a[None, :, None, None] * X[None, None, :, :]
        return (diff ** 2).sum(-1)

    def denoiser(U, X, a, b):
        """D*_t(u) = Σ_k softmax_k(-||u - a x_k||²/(2b²)) x_k  (Eq. 35)."""
        sqd = _sq_dist(U, X, a)
        logw = -sqd / (2.0 * b[None, :, None] ** 2)
        logw -= logw.max(axis=-1, keepdims=True)
        w = np.exp(logw)
        w /= w.sum(axis=-1, keepdims=True)
        return np.einsum("gtn,nd->gtd", w, X)

    def normalized_p_t_given_u(U, X, a, b, t_grid):
        """p(t|u) on the t_grid, renormalized with the trapezoidal rule (Eq. 36)."""
        D = X.shape[-1]
        sqd = _sq_dist(U, X, a)
        log_gauss = -sqd / (2.0 * b[None, :, None] ** 2) - 0.5 * D * np.log(
            2.0 * np.pi * b[None, :, None] ** 2
        )
        log_p = np.logaddexp.reduce(log_gauss, axis=-1)
        log_p -= log_p.max(axis=-1, keepdims=True)
        p = np.exp(log_p)
        p /= np.trapezoid(p, t_grid, axis=-1)[:, None]
        return p

    def grad_E_marg(U, X, t_grid, schedule=fm_schedule):
        """∇E_marg(u) = E_{t|u}[(u - a(t) D*_t(u)) / b(t)²]  (Eq. 11)."""
        a, b = schedule(t_grid)
        Dstar = denoiser(U, X, a, b)
        p = normalized_p_t_given_u(U, X, a, b, t_grid)
        integrand = (U[:, None, :] - a[None, :, None] * Dstar) / (b[None, :, None] ** 2)
        return np.trapezoid(p[..., None] * integrand, t_grid, axis=1)

    def autonomous_field(U, X, t_grid, schedule, param):
        """f*(u) = E_{t|u}[(d/b) u + (c - d a/b) D*_t(u)]  (Eq. 33).

        This is what a noise-blind network would converge to: a single
        time-invariant vector field that averages the conditional target
        f*_t over the posterior p(t|u).
        """
        a, b = schedule(t_grid)
        c, d = param(t_grid)
        Dstar = denoiser(U, X, a, b)
        p = normalized_p_t_given_u(U, X, a, b, t_grid)
        coeff_u = (d / b)[None, :, None]
        coeff_D = (c - d * a / b)[None, :, None]
        f_t = coeff_u * U[:, None, :] + coeff_D * Dstar
        return np.trapezoid(p[..., None] * f_t, t_grid, axis=1)

    # --- stability analysis (Eq. 63, App. F) ---

    def nu_of_t(t_grid, schedule, param):
        """Sampler drift gain |ν(t)| = |ḃa - ȧb| / |ad - bc|  (Eq. 63).

        Derivatives via central finite differences so any schedule works
        (including user-defined b(t) = t^k), without hand-derived Jacobians.
        """
        t_arr = np.asarray(t_grid, dtype=float)
        eps = np.minimum(1e-6, t_arr / 3)
        a_p, b_p = schedule(t_arr + eps)
        a_m, b_m = schedule(np.maximum(t_arr - eps, 1e-12))
        a_dot = (a_p - a_m) / (2 * eps)
        b_dot = (b_p - b_m) / (2 * eps)
        a, b = schedule(t_arr)
        c, d = param(t_arr)
        return np.abs((b_dot * a - a_dot * b) / (a * d - b * c + 1e-30))

    def make_custom_schedule(k):
        """Build a schedule with b(t) = t^k and a(t) = 1 - t (generalized FM).

        k = 1 recovers Flow Matching. k = 0.5 recovers the √t noise growth
        that DDPM uses (but with linear signal decay, not VP).
        """

        def schedule(t):
            t = np.asarray(t, dtype=float)
            return 1.0 - t, t ** k

        return schedule

    # --- Energy-Aligned Decomposition (Eq. 14 / Eq. 56) ---

    def three_term_decomposition(U, X, t_grid, schedule, param):
        """Split f*(u) into Natural Gradient + Transport Correction + Linear Drift.

        Uses the identity f*_t(u) = λ(t) ∇E_t(u) + (c/a) u with
        λ(t) = (b/a)(d·a − c·b). Taking expectation over p(t|u) and
        decomposing E[λ·∇E_t] = λ̄ E[∇E_t] + Cov(λ, ∇E_t) gives:

            f*(u) = λ̄(u) ∇E_marg(u)
                  + E_{t|u}[(λ(t) - λ̄(u)) (∇E_t(u) - ∇E_marg(u))]
                  + c̄_scale(u) u

        where c̄_scale(u) = E_{t|u}[c(t)/a(t)]. Returns (NG, TC, LD) each (G, D).
        """
        a, b = schedule(t_grid)
        c, d = param(t_grid)
        Dstar = denoiser(U, X, a, b)
        p = normalized_p_t_given_u(U, X, a, b, t_grid)

        lam_t = (b / a) * (d * a - c * b)          # (T,)
        c_over_a = c / a                           # (T,)
        grad_E_t = (U[:, None, :] - a[None, :, None] * Dstar) / (b[None, :, None] ** 2)

        lam_bar = np.trapezoid(p * lam_t[None, :], t_grid, axis=-1)     # (G,)
        c_bar = np.trapezoid(p * c_over_a[None, :], t_grid, axis=-1)    # (G,)
        grad_E_marg_val = np.trapezoid(p[..., None] * grad_E_t, t_grid, axis=1)  # (G, D)

        dev_lam = lam_t[None, :] - lam_bar[:, None]                     # (G, T)
        dev_grad = grad_E_t - grad_E_marg_val[:, None, :]               # (G, T, D)

        NG = lam_bar[:, None] * grad_E_marg_val
        TC = np.trapezoid(p[..., None] * dev_lam[..., None] * dev_grad, t_grid, axis=1)
        LD = c_bar[:, None] * U
        return NG, TC, LD

    return (
        autonomous_field,
        d_ball_embedded,
        edm_schedule,
        fm_schedule,
        grad_E_marg,
        make_custom_schedule,
        normalized_p_t_given_u,
        nu_of_t,
        param_eps,
        param_v,
        param_x,
        ring_2d,
        ring_embedded,
        three_term_decomposition,
        vp_schedule,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # The Geometry of Noise
    ### Why diffusion models don't need to know the noise level

    A single time-invariant vector field can generate high-quality samples despite
    the marginal energy landscape having infinitely deep potential wells at every
    data point. This notebook unpacks why — with 2D toys, closed-form fields, and
    a live stability diagnosis.

    _Paper: Sahraee-Ardakan, Delbracio, Milanfar (Google) — arXiv:2602.18428v1_
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. The mystery — a landscape with infinite wells

    Define the marginal energy $E_\text{marg}(u) = -\log p(u)$. Its gradient can
    be written as a posterior-weighted expectation over the noise level (Eq. 11):

    $$\nabla E_\text{marg}(u) \;=\; \mathbb{E}_{t\mid u}\!\left[\frac{u - a(t)\,D^*_t(u)}{b(t)^2}\right]$$

    where $D^*_t(u) = \mathbb{E}[x \mid u, t]$ is the conditional posterior mean
    (a softmax-weighted barycenter over the dataset) and $p(t \mid u)$ is the
    posterior over noise levels given the observation $u$.

    The paper's central claim: as $u \to x_k$ for any datum $x_k$, this gradient
    **diverges**. The marginal energy has an infinitely deep potential well at
    every training point.

    Below: a horizontal slice $u_2 = 0$ through a 64-point 2D ring. On log scale,
    the gradient magnitude spikes 2–3 orders of magnitude at every point where
    the slice crosses the data. Any plain gradient descent here would oscillate
    or diverge at every datum — yet noise-blind diffusion models navigate this
    landscape stably. How?
    """)
    return


@app.cell
def _(fm_schedule, grad_E_marg, np, plt, ring_2d):
    X_ring = ring_2d(64)
    line = np.stack([np.linspace(-1.5, 1.5, 400), np.zeros(400)], axis=1)
    t_grid = np.geomspace(1e-4, 1.0, 512)
    grads = grad_E_marg(line, X_ring, t_grid, fm_schedule)
    norms = np.linalg.norm(grads, axis=-1)

    fig_s1, (ax_s1a, ax_s1b) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]}
    )
    ax_s1a.scatter(X_ring[:, 0], X_ring[:, 1], c="k", s=12, zorder=3)
    ax_s1a.axhline(0, color="C3", lw=1.5, alpha=0.85, label=r"slice $u_2=0$")
    ax_s1a.set(
        aspect="equal", xlim=(-1.5, 1.5), ylim=(-1.5, 1.5),
        title="2D ring + horizontal slice", xlabel=r"$u_1$", ylabel=r"$u_2$",
    )
    ax_s1a.legend(loc="lower right", fontsize=9)

    ax_s1b.semilogy(line[:, 0], norms, lw=1.5)
    ax_s1b.axvline(-1.0, color="k", ls="--", alpha=0.4)
    ax_s1b.axvline(1.0, color="k", ls="--", alpha=0.4, label="data on slice")
    ax_s1b.set(
        xlabel=r"$u_1$  (with $u_2 = 0$)",
        ylabel=r"$\|\nabla E_\mathrm{marg}(u)\|$  (log scale)",
        title="Gradient magnitude spikes at every data point",
    )
    ax_s1b.grid(alpha=0.3, which="both")
    ax_s1b.legend(loc="upper center", fontsize=9)

    fig_s1.tight_layout()
    fig_s1
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The closed-form field — no training required

    If we *did* train a noise-blind network with infinite data and capacity,
    what field $f^*(u)$ would it converge to? The paper answers this in
    closed form (Eq. 33):

    $$f^*(u) \;=\; \mathbb{E}_{t\mid u}\!\left[\frac{d(t)}{b(t)}\,u \;+\; \left(c(t) - \frac{d(t)\,a(t)}{b(t)}\right) D^*_t(u)\right]$$

    where $(a(t), b(t))$ is the **schedule** ($u_t = a(t)x + b(t)\varepsilon$),
    $(c(t), d(t))$ is the **parameterization** ($r(t) = c(t)x + d(t)\varepsilon$,
    defining what the network is asked to predict), and $D^*_t(u)$ is the
    softmax-weighted barycenter of the data.

    Pick a schedule and a parameterization below. Each of the 9 combinations
    produces a different time-invariant vector field. All of them point toward
    the ring; but only some of them, when you actually *sample* with them, give
    stable generation — that's §3's story.
    """)
    return


@app.cell
def _(mo):
    schedule_pick = mo.ui.dropdown(
        options={
            "Flow Matching  (a=1-t, b=t)": "fm",
            "DDPM  (a=√(1-t), b=√t)": "vp",
            "EDM-like  (a=1, b=t)": "edm",
        },
        value="Flow Matching  (a=1-t, b=t)",
        label="Schedule",
    )
    param_pick = mo.ui.dropdown(
        options={
            "velocity  (c=-1, d=1)": "v",
            "noise  (c=0, d=1)": "eps",
            "signal  (c=1, d=0)": "x",
        },
        value="velocity  (c=-1, d=1)",
        label="Parameterization",
    )
    mo.hstack([schedule_pick, param_pick], justify="start", gap=2)
    return param_pick, schedule_pick


@app.cell
def _(
    autonomous_field,
    edm_schedule,
    fm_schedule,
    np,
    param_eps,
    param_pick,
    param_v,
    param_x,
    plt,
    ring_2d,
    schedule_pick,
    vp_schedule,
):
    _sched_map = {"fm": fm_schedule, "vp": vp_schedule, "edm": edm_schedule}
    _param_map = {"v": param_v, "eps": param_eps, "x": param_x}
    _sched_fn = _sched_map[schedule_pick.value]
    _param_fn = _param_map[param_pick.value]

    X_ring_s2 = ring_2d(64)
    _gs = np.linspace(-1.5, 1.5, 32)
    U_grid = np.stack(np.meshgrid(_gs, _gs, indexing="xy"), axis=-1).reshape(-1, 2)
    t_grid_s2 = np.linspace(1e-2, 1.0, 64)
    F_star = autonomous_field(U_grid, X_ring_s2, t_grid_s2, _sched_fn, _param_fn)

    F_mag = np.linalg.norm(F_star, axis=-1)
    _clip = np.quantile(F_mag, 0.98)  # cap arrows in tail for readable display
    _scale = F_star / np.maximum(F_mag[:, None], 1e-8) * np.minimum(F_mag[:, None], _clip)

    fig_s2, ax_s2 = plt.subplots(figsize=(6.5, 6))
    ax_s2.quiver(
        U_grid[:, 0], U_grid[:, 1],
        _scale[:, 0], _scale[:, 1],
        F_mag,
        angles="xy", scale_units="xy", scale=5.0,
        width=0.003, cmap="viridis", alpha=0.8,
    )
    ax_s2.scatter(X_ring_s2[:, 0], X_ring_s2[:, 1], c="red", s=12, zorder=3, label="data")
    ax_s2.set(
        aspect="equal", xlim=(-1.5, 1.5), ylim=(-1.5, 1.5),
        title=f"f*(u)  —  schedule: {schedule_pick.value},  param: {param_pick.value}",
        xlabel=r"$u_1$", ylabel=r"$u_2$",
    )
    ax_s2.legend(loc="upper right", fontsize=9)
    fig_s2.tight_layout()
    fig_s2
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Stability badge — why noise-prediction fails

    All 9 fields in §2 pointed toward the ring. So why does noise-blind DDPM
    produce pure noise on CIFAR-10 (paper Fig. 2), while noise-blind Flow
    Matching produces coherent images?

    The sampler ODE is $du/dt = \mu(t)\,u + \nu(t)\,f^*(u)$ (Eq. 63). When the
    network's output deviates from the *true* conditional target $f^*_t$ by an
    error $\varepsilon(u)$, the drift picks up a perturbation
    $\Delta v = |\nu(t)| \cdot \|\varepsilon\|$. Stability hinges on $\nu(t)$:

    $$\nu(t) \;=\; \frac{\dot b(t)\,a(t) - \dot a(t)\,b(t)}{a(t)\,d(t) - b(t)\,c(t)}$$

    - **Velocity + FM**: $\nu \equiv 1$. Perturbations stay bounded.
    - **Noise + DDPM (VP)**: $\nu \sim 1/\sqrt{t}$ as $t \to 0$. Perturbations blow up.
    - **Signal + EDM**: $\nu$ grows polynomially at $t \to 0$, but the error itself
      decays *exponentially* (Eqs. 58–60). Net: still stable.

    Pick a schedule and parameterization below. The log-log plot of $|\nu(t)|$
    shows whether it stays bounded. The **custom** schedule lets you set
    $b(t) = t^k$ — try to "save" noise-prediction by tuning $k$.
    """)
    return


@app.cell
def _(mo):
    schedule_pick_s3 = mo.ui.dropdown(
        options={
            "Flow Matching  (a=1-t, b=t)": "fm",
            "DDPM / VP  (a=√(1-t), b=√t)": "vp",
            "EDM-like  (a=1, b=t)": "edm",
            "Custom:  a=1-t, b=t^k": "custom",
        },
        value="Flow Matching  (a=1-t, b=t)",
        label="Schedule",
    )
    param_pick_s3 = mo.ui.dropdown(
        options={
            "velocity  (c=-1, d=1)": "v",
            "noise  (c=0, d=1)": "eps",
            "signal  (c=1, d=0)": "x",
        },
        value="velocity  (c=-1, d=1)",
        label="Parameterization",
    )
    k_slider = mo.ui.slider(
        start=0.3, stop=2.0, step=0.05, value=1.0,
        label="k  (only used when schedule = 'Custom')",
        show_value=True,
    )
    mo.vstack(
        [mo.hstack([schedule_pick_s3, param_pick_s3], justify="start", gap=2), k_slider]
    )
    return k_slider, param_pick_s3, schedule_pick_s3


@app.cell
def _(
    edm_schedule,
    fm_schedule,
    k_slider,
    make_custom_schedule,
    np,
    nu_of_t,
    param_eps,
    param_pick_s3,
    param_v,
    param_x,
    plt,
    schedule_pick_s3,
    vp_schedule,
):
    _builtins = {"fm": fm_schedule, "vp": vp_schedule, "edm": edm_schedule}
    if schedule_pick_s3.value == "custom":
        _sched_fn_s3 = make_custom_schedule(k_slider.value)
        _sched_label = f"Custom b(t)=t^{k_slider.value:.2f}"
    else:
        _sched_fn_s3 = _builtins[schedule_pick_s3.value]
        _sched_label = {"fm": "FM", "vp": "DDPM/VP", "edm": "EDM"}[schedule_pick_s3.value]
    _param_map = {"v": param_v, "eps": param_eps, "x": param_x}
    _param_fn_s3 = _param_map[param_pick_s3.value]
    _param_label = {"v": "velocity", "eps": "noise", "x": "signal"}[param_pick_s3.value]

    _t = np.geomspace(1e-6, 0.99, 400)
    _nu = nu_of_t(_t, _sched_fn_s3, _param_fn_s3)

    # Verdict: does |ν| blow up as t → 0?  Compare t→0 tail mean to mid-t median.
    _low = _nu[:20].mean()
    _mid = np.median(_nu[200:300])
    _ratio = _low / max(_mid, 1e-30)
    if _ratio < 3.0 and np.isfinite(_nu).all():
        _verdict, _color = "STABLE  ✓", "#0a8a4e"
    elif _ratio < 30.0:
        _verdict, _color = "MARGINAL  ~", "#c07a00"
    else:
        _verdict, _color = "UNSTABLE  ✗", "#b72a2a"

    fig_s3, ax_s3 = plt.subplots(figsize=(9, 4.5))
    ax_s3.loglog(_t, _nu, lw=2, color=_color)
    ax_s3.axhline(1.0, color="k", ls=":", alpha=0.4, label=r"$|\nu|=1$ reference")
    ax_s3.set(
        xlabel=r"$t$  (log)",
        ylabel=r"$|\nu(t)|$  (log)",
        title=f"Sampler gain for  {_sched_label}  ×  {_param_label}",
    )
    ax_s3.grid(alpha=0.3, which="both")
    ax_s3.legend(loc="upper right", fontsize=9)
    ax_s3.text(
        0.02, 0.95, _verdict,
        transform=ax_s3.transAxes, fontsize=16, fontweight="bold", color=_color,
        va="top", ha="left",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": _color, "lw": 1.5},
    )
    ax_s3.text(
        0.02, 0.80, f"low-t/mid-t ratio: {_ratio:.1f}×",
        transform=ax_s3.transAxes, fontsize=9, color="gray", va="top", ha="left",
    )
    fig_s3.tight_layout()
    fig_s3
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Three-term decomposition — inside the autonomous field  _(custom extension)_

    The paper's Eq. 14 splits $f^*(u)$ into three geometrically distinct pieces
    but doesn't visualize them. Let's fix that.

    $$f^*(u) \;=\; \underbrace{\bar{\lambda}(u)\,\nabla E_\text{marg}(u)}_{\text{Natural Gradient}}
    \;+\; \underbrace{\mathbb{E}_{t\mid u}[(\lambda(t) - \bar{\lambda})(\nabla E_t(u) - \nabla E_\text{marg})]}_{\text{Transport Correction}}
    \;+\; \underbrace{\bar{c}_\text{scale}(u)\,u}_{\text{Linear Drift}}$$

    with $\lambda(t) = (b/a)(d\,a - c\,b)$ and $\bar{c}_\text{scale}(u) = \mathbb{E}_{t\mid u}[c(t)/a(t)]$.

    Each term tells you something different:
    - **Natural Gradient** — descent on the marginal energy, reweighted by $\bar\lambda$. Points *away* from data (direction of decreasing $p$).
    - **Transport Correction** — the covariance between the time-dependent gain and the time-dependent score. Vanishes in the concentration regime (high $D-d$, or $u$ near the manifold).
    - **Linear Drift** — pulls along $u$ itself, purely from the parameterization.

    Individually, NG and TC are often *huge*; they largely cancel so that $f^*(u)$ ends up small and well-behaved. That cancellation is the paper's thesis in one picture.

    Move the point $u$ with the sliders below. Watch the three vectors recombine.
    """)
    return


@app.cell
def _(mo):
    u1_slider = mo.ui.slider(
        start=-1.5, stop=1.5, step=0.05, value=1.2,
        label=r"$u_1$", show_value=True,
    )
    u2_slider = mo.ui.slider(
        start=-1.5, stop=1.5, step=0.05, value=0.3,
        label=r"$u_2$", show_value=True,
    )
    mo.hstack([u1_slider, u2_slider], justify="start", gap=2)
    return u1_slider, u2_slider


@app.cell
def _(
    fm_schedule,
    np,
    param_v,
    plt,
    ring_2d,
    three_term_decomposition,
    u1_slider,
    u2_slider,
):
    X_ring_s4 = ring_2d(64)
    _u = np.array([[u1_slider.value, u2_slider.value]])
    _tg = np.linspace(1e-2, 0.99, 128)

    _NG, _TC, _LD = three_term_decomposition(_u, X_ring_s4, _tg, fm_schedule, param_v)
    _fstar = _NG + _TC + _LD
    _terms = [
        ("Natural Gradient  (λ̄·∇E_marg)", _NG[0], "#1f77b4"),
        ("Transport Correction", _TC[0], "#ff7f0e"),
        ("Linear Drift  (c̄·u)", _LD[0], "#2ca02c"),
        ("f*(u) = sum", _fstar[0], "#000000"),
    ]
    _mags = [np.linalg.norm(v) for _, v, _ in _terms]
    _max_mag = max(_mags[:-1]) or 1.0  # scale to biggest term (usually NG or TC)
    _display_scale = 0.9 / _max_mag     # fit inside a ~1-unit arrow at max

    fig_s4, ax_s4 = plt.subplots(figsize=(7, 7))
    ax_s4.scatter(X_ring_s4[:, 0], X_ring_s4[:, 1], c="red", s=8, alpha=0.7, zorder=2)
    ax_s4.plot(_u[0, 0], _u[0, 1], "ko", markersize=9, zorder=4)
    for _label, _v, _color in _terms:
        _v_display = _v * _display_scale
        _lw = 3.0 if _label.startswith("f*") else 2.0
        ax_s4.annotate(
            "", xy=_u[0] + _v_display, xytext=_u[0],
            arrowprops={"arrowstyle": "->", "color": _color, "lw": _lw,
                        "shrinkA": 0, "shrinkB": 0},
            zorder=5,
        )
        ax_s4.plot([], [], color=_color, lw=_lw, label=_label)  # legend proxy

    ax_s4.set(
        aspect="equal", xlim=(-1.8, 1.8), ylim=(-1.8, 1.8),
        title="Eq. 14 decomposition of f*(u)   —   FM schedule × velocity param",
        xlabel=r"$u_1$", ylabel=r"$u_2$",
    )
    ax_s4.legend(loc="lower left", fontsize=8, framealpha=0.9)
    _info = (
        f"‖NG‖ = {_mags[0]:7.3f}    "
        f"‖TC‖ = {_mags[1]:7.3f}    "
        f"‖LD‖ = {_mags[2]:7.3f}    "
        f"‖f*‖ = {_mags[3]:7.3f}    "
        f"(arrows scaled ×{_display_scale:.3f})"
    )
    ax_s4.text(
        0.02, 0.98, _info, transform=ax_s4.transAxes, fontsize=8.5,
        va="top", ha="left", family="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
              "edgecolor": "lightgray", "lw": 1},
    )
    fig_s4.tight_layout()
    fig_s4
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. The dimension ladder — concentration of $p(t \mid u)$

    §4 revealed that the Transport Correction can be huge on a 2D ring. But on
    real data — CIFAR-10 at $D=3072$, ImageNet at $D \ge 150\,000$ — noise-blind
    models generate clean samples. Why?

    **Answer:** the posterior $p(t \mid u)$ concentrates as the ambient dimension
    grows. Specifically (App. B, Lemma 6), for data of intrinsic dim $d$ lifted to
    $\mathbb{R}^D$ with $D - d > 2$, the posterior width decays as
    $O(1/\sqrt{D-d})$. In the limit, $p(t \mid u) \to \delta(t - \hat t(u))$, which
    makes the covariance term (Transport Correction) vanish (§5 of the paper).
    $f^*$ reduces to a purely Riemannian flow along the natural gradient.

    The paper demonstrates this empirically with a 2D ring embedded in
    $\mathbb{R}^D$ for $D \in \{2, 8, 32, 128\}$ (Fig. 5). Below: the same ladder,
    plotted as $p(t \mid u)$ for a test point a fixed distance off the ring.
    Slide to see how the posterior sharpens.
    """)
    return


@app.cell
def _(mo):
    delta_slider = mo.ui.slider(
        start=0.02, stop=1.0, step=0.02, value=0.1,
        label=r"$\delta$ — test-point radial offset from ring",
        show_value=True,
    )
    delta_slider
    return (delta_slider,)


@app.cell
def _(
    delta_slider,
    fm_schedule,
    normalized_p_t_given_u,
    np,
    plt,
    ring_embedded,
):
    _t_grid = np.geomspace(1e-3, 0.99, 400)
    _a, _b = fm_schedule(_t_grid)
    _u_2d = np.array([[1.0 + delta_slider.value, 0.0]])

    _D_ladder = [2, 8, 32, 128]
    _colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]

    fig_s5, ax_s5 = plt.subplots(figsize=(9, 4.8))
    for _D, _color in zip(_D_ladder, _colors):
        _X_D, _P = ring_embedded(64, _D, seed=0)
        _u_D = _u_2d @ _P.T                      # (1, D)
        _p = normalized_p_t_given_u(_u_D, _X_D, _a, _b, _t_grid)[0]
        # Width moments for the legend label
        _mean = np.trapezoid(_t_grid * _p, _t_grid)
        _std = np.sqrt(np.trapezoid((_t_grid - _mean) ** 2 * _p, _t_grid))
        ax_s5.semilogx(
            _t_grid, _p,
            color=_color, lw=2,
            label=f"D = {_D:3d}   (std≈{_std:.3f},  mean t̂≈{_mean:.3f})",
        )

    ax_s5.set(
        xlabel=r"$t$  (log)",
        ylabel=r"$p(t \mid u)$",
        title=(
            f"Posterior over noise level at u = (1+{delta_slider.value:.2f}, 0)  —  "
            f"sharpens as D grows"
        ),
    )
    ax_s5.grid(alpha=0.3, which="both")
    ax_s5.legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig_s5.tight_layout()
    fig_s5
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. The 2D race — noise-blind vs noise-conditioned (trained models)

    Everything so far has been closed-form. Now let's actually **train two tiny
    MLPs** (~8k parameters each) on the 2D ring and see what samples they
    produce. Both predict the FM velocity target $v = \varepsilon - x$. The only
    difference:

    - **FM-Cond**: takes $(u, t)$ as input — the standard, paper-baseline setup.
    - **FM-Blind**: takes only $u$ — no noise-level signal. It has to average over
      all $t$ it saw during training, reconstructing $f^*(u)$ from §2.

    Checkpoints were pre-trained offline by `scripts/geometry_of_noise/train_2d_race.py`
    (20k Adam steps each, ~6 seconds on a laptop CPU) and shipped at
    `artifacts/geometry_of_noise/checkpoints/`. The notebook's live path only
    *samples*; it never trains.

    Side-by-side below: 512 particles started at $u(1) \sim \mathcal{N}(0, I)$
    and integrated backward with 100 Euler steps to $u(0)$ using each model's
    predicted velocity.
    """)
    return


@app.cell
def _():
    import torch
    import torch.nn as nn

    class MLP2D(nn.Module):
        """FM-velocity net on 2D. Set cond=True to concat t as an extra input."""

        def __init__(self, cond: bool, hidden: int = 64, depth: int = 3):
            super().__init__()
            self.cond = cond
            in_dim = 3 if cond else 2
            layers = []
            dim = in_dim
            for _ in range(depth):
                layers.extend([nn.Linear(dim, hidden), nn.SiLU()])
                dim = hidden
            layers.append(nn.Linear(dim, 2))
            self.net = nn.Sequential(*layers)

        def forward(self, u, t):
            if self.cond:
                if t.ndim == 1:
                    t = t.unsqueeze(-1)
                return self.net(torch.cat([u, t], dim=-1))
            return self.net(u)

    @torch.no_grad()
    def euler_sample(model, n=512, steps=100, seed=0):
        """Integrate du/dt = v(u, t) backward from t=1 to t=0 with Euler steps."""
        torch.manual_seed(seed)
        u = torch.randn(n, 2)
        dt = 1.0 / steps
        for i in range(steps):
            t_val = 1.0 - i * dt
            t = torch.full((n,), t_val)
            v = model(u, t)
            u = u - v * dt
        return u.numpy()

    return MLP2D, euler_sample, torch


@app.cell
def _(MLP2D, asset, torch):
    model_blind = MLP2D(cond=False).eval()
    model_blind.load_state_dict(
        torch.load(
            asset("artifacts/geometry_of_noise/checkpoints/fm_blind.pt"),
            map_location="cpu", weights_only=True,
        )
    )
    model_cond = MLP2D(cond=True).eval()
    model_cond.load_state_dict(
        torch.load(
            asset("artifacts/geometry_of_noise/checkpoints/fm_cond.pt"),
            map_location="cpu", weights_only=True,
        )
    )
    return model_blind, model_cond


@app.cell
def _(mo):
    seed_slider = mo.ui.slider(
        start=0, stop=99, step=1, value=0,
        label="sampling seed", show_value=True,
    )
    seed_slider
    return (seed_slider,)


@app.cell
def _(euler_sample, model_blind, model_cond, np, plt, ring_2d, seed_slider):
    _X = ring_2d(64)
    _samples_blind = euler_sample(model_blind, n=512, seed=seed_slider.value)
    _samples_cond = euler_sample(model_cond, n=512, seed=seed_slider.value)

    def _on_ring_frac(samples):
        r = np.linalg.norm(samples, axis=-1)
        return float(np.mean(np.abs(r - 1.0) < 0.1))

    fig_s6, (ax_s6a, ax_s6b) = plt.subplots(1, 2, figsize=(11, 5.4))
    for _ax, _samples, _title, _color in [
        (ax_s6a, _samples_blind, "FM-Blind  (no t input)", "#1f77b4"),
        (ax_s6b, _samples_cond, "FM-Cond  (with t input)", "#2ca02c"),
    ]:
        _ax.scatter(_samples[:, 0], _samples[:, 1], s=6, color=_color, alpha=0.5, label="samples")
        _theta = np.linspace(0, 2 * np.pi, 200)
        _ax.plot(np.cos(_theta), np.sin(_theta), "r-", lw=1.5, alpha=0.8, label="true ring")
        _frac = _on_ring_frac(_samples)
        _ax.set(
            aspect="equal", xlim=(-1.8, 1.8), ylim=(-1.8, 1.8),
            title=f"{_title}\non-ring fraction: {_frac:.1%}",
            xlabel=r"$u_1$", ylabel=r"$u_2$",
        )
        _ax.legend(loc="lower right", fontsize=8)
        _ax.grid(alpha=0.25)
    fig_s6.tight_layout()
    fig_s6
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. The MNIST payoff — blind on real data

    Two tiny U-Nets (~702k params each, ~2.7 MB checkpoints) trained offline for
    25 epochs on MNIST — one noise-blind, one conditioned on $t$. Both predict
    the FM velocity target $v = \varepsilon - x$ on the 28×28 pixel grid.

    Training script: `scripts/geometry_of_noise/train_mnist.py`. Runs in ~2–3
    minutes per model on Apple Silicon (MPS) or ~30 min on CPU. The notebook
    below **only samples** — it never trains.

    Samples below share the same seed between the two panels, so column-by-
    column you can compare what each model generates from identical starting
    noise. The paper's claim: noise-blind ≈ noise-conditioned visually. See for
    yourself.
    """)
    return


@app.cell
def _(torch):
    import torch.nn as _nn
    import torch.nn.functional as _F

    class UNetMNIST(_nn.Module):
        """Tiny U-Net for 28×28 grayscale. cond=True concats t as a 2nd channel."""

        def __init__(self, cond: bool, base: int = 32):
            super().__init__()
            self.cond = cond
            in_ch = 2 if cond else 1
            self.enc1 = _nn.Sequential(
                _nn.Conv2d(in_ch, base, 3, padding=1), _nn.SiLU(),
                _nn.Conv2d(base, base, 3, padding=1), _nn.SiLU(),
            )
            self.down1 = _nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
            self.enc2 = _nn.Sequential(
                _nn.Conv2d(base * 2, base * 2, 3, padding=1), _nn.SiLU(),
                _nn.Conv2d(base * 2, base * 2, 3, padding=1), _nn.SiLU(),
            )
            self.down2 = _nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)
            self.mid = _nn.Sequential(
                _nn.Conv2d(base * 4, base * 4, 3, padding=1), _nn.SiLU(),
                _nn.Conv2d(base * 4, base * 4, 3, padding=1), _nn.SiLU(),
            )
            self.up1 = _nn.Conv2d(base * 4, base * 2, 3, padding=1)
            self.dec1 = _nn.Sequential(
                _nn.Conv2d(base * 4, base * 2, 3, padding=1), _nn.SiLU(),
                _nn.Conv2d(base * 2, base * 2, 3, padding=1), _nn.SiLU(),
            )
            self.up2 = _nn.Conv2d(base * 2, base, 3, padding=1)
            self.dec2 = _nn.Sequential(
                _nn.Conv2d(base * 2, base, 3, padding=1), _nn.SiLU(),
                _nn.Conv2d(base, base, 3, padding=1), _nn.SiLU(),
            )
            self.out = _nn.Conv2d(base, 1, 3, padding=1)

        def forward(self, u, t):
            if self.cond:
                t = t.view(-1, 1, 1, 1).expand(-1, 1, u.shape[-2], u.shape[-1])
                u = torch.cat([u, t], dim=1)
            e1 = self.enc1(u)
            d1 = self.down1(e1)
            e2 = self.enc2(d1)
            d2 = self.down2(e2)
            m = self.mid(d2)
            u1 = _F.interpolate(m, scale_factor=2, mode="nearest")
            u1 = self.up1(u1)
            u1 = self.dec1(torch.cat([u1, e2], dim=1))
            u2 = _F.interpolate(u1, scale_factor=2, mode="nearest")
            u2 = self.up2(u2)
            u2 = self.dec2(torch.cat([u2, e1], dim=1))
            return self.out(u2)

    @torch.no_grad()
    def sample_mnist(model, n: int = 16, steps: int = 100, seed: int = 0):
        torch.manual_seed(seed)
        u = torch.randn(n, 1, 28, 28)
        dt = 1.0 / steps
        for i in range(steps):
            t_val = 1.0 - i * dt
            t = torch.full((n,), t_val)
            v = model(u, t)
            u = u - v * dt
        return ((u + 1.0) / 2.0).clamp(0, 1).numpy().reshape(n, 28, 28)

    return UNetMNIST, sample_mnist


@app.cell
def _(UNetMNIST, asset, torch):
    unet_blind = UNetMNIST(cond=False).eval()
    unet_blind.load_state_dict(
        torch.load(
            asset("artifacts/geometry_of_noise/checkpoints/unet_fm_blind_mnist.pt"),
            map_location="cpu", weights_only=True,
        )
    )
    unet_cond = UNetMNIST(cond=True).eval()
    unet_cond.load_state_dict(
        torch.load(
            asset("artifacts/geometry_of_noise/checkpoints/unet_fm_cond_mnist.pt"),
            map_location="cpu", weights_only=True,
        )
    )
    return unet_blind, unet_cond


@app.cell
def _(mo):
    seed_slider_mnist = mo.ui.slider(
        start=0, stop=99, step=1, value=0,
        label="sampling seed (MNIST)", show_value=True,
    )
    seed_slider_mnist
    return (seed_slider_mnist,)


@app.cell
def _(plt, sample_mnist, seed_slider_mnist, unet_blind, unet_cond):
    _blind_imgs = sample_mnist(unet_blind, n=16, steps=100, seed=seed_slider_mnist.value)
    _cond_imgs = sample_mnist(unet_cond, n=16, steps=100, seed=seed_slider_mnist.value)

    fig_s7, axes_s7 = plt.subplots(2, 16, figsize=(13, 2.4))
    for _row, (_imgs, _label) in enumerate([
        (_blind_imgs, "FM-Blind"),
        (_cond_imgs, "FM-Cond"),
    ]):
        for _col in range(16):
            _ax = axes_s7[_row, _col]
            _ax.imshow(_imgs[_col], cmap="gray_r", vmin=0, vmax=1)
            _ax.axis("off")
        axes_s7[_row, 0].set_ylabel(
            _label, rotation=0, ha="right", va="center", labelpad=30, fontsize=11
        )
    fig_s7.suptitle(
        f"MNIST samples (same seed {seed_slider_mnist.value}, 100 Euler steps)",
        fontsize=11,
    )
    fig_s7.tight_layout()
    fig_s7
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Fragility probe — concentration depends on the *gap*  _(custom extension)_

    §5 showed $p(t \mid u)$ sharpens as ambient $D$ grows. The theorem in
    App. B is more precise: the concentration rate is $O(1/\sqrt{D-d})$ — so
    what matters is the **gap** between ambient and intrinsic dimension.

    To probe this, we hold ambient $D$ fixed and vary the intrinsic dimension
    $d$ by sampling data from a $d$-dimensional unit ball, embedded in $\mathbb{R}^D$
    via a random orthonormal projection. The paper does not vary $d$; this is
    a novel direction the theory predicts but the authors don't visualize.

    As $d$ grows toward $D$, the posterior $p(t \mid u)$ should broaden — the
    network loses its inductive "certainty" about the noise level and the
    Transport Correction from §4 stops vanishing.

    This is the notebook's third custom extension, alongside the three-term
    decomposition visualizer (§4) and the custom-schedule stability challenge
    (§3).
    """)
    return


@app.cell
def _(mo):
    ambient_D = mo.ui.slider(
        start=4, stop=32, step=1, value=16,
        label=r"ambient $D$", show_value=True,
    )
    delta_slider_s8 = mo.ui.slider(
        start=0.02, stop=1.0, step=0.02, value=0.1,
        label=r"test-point offset $\delta$", show_value=True,
    )
    mo.hstack([ambient_D, delta_slider_s8], justify="start", gap=2)
    return ambient_D, delta_slider_s8


@app.cell
def _(
    ambient_D,
    d_ball_embedded,
    delta_slider_s8,
    fm_schedule,
    normalized_p_t_given_u,
    np,
    plt,
):
    _D = int(ambient_D.value)
    _t_grid = np.geomspace(1e-4, 0.99, 400)
    _a, _b = fm_schedule(_t_grid)

    # d ladder, gracefully capping at D - 1 so the gap is always > 0
    _d_ladder = [d for d in [1, 2, 4, 8, 16] if d < _D][:5]
    _colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

    fig_s8, ax_s8 = plt.subplots(figsize=(9, 4.8))
    for _d, _color in zip(_d_ladder, _colors):
        _X_D, _P = d_ball_embedded(n=128, d=_d, D=_D, seed=0)
        # Test point: δ in the first data-space axis, push through projection
        _u_d = np.zeros((1, _d))
        _u_d[0, 0] = 1.0 + delta_slider_s8.value   # slightly outside the ball
        _u_D = _u_d @ _P.T
        _p = normalized_p_t_given_u(_u_D, _X_D, _a, _b, _t_grid)[0]
        _mean = np.trapezoid(_t_grid * _p, _t_grid)
        _std = np.sqrt(np.trapezoid((_t_grid - _mean) ** 2 * _p, _t_grid))
        ax_s8.semilogx(
            _t_grid, _p,
            color=_color, lw=2,
            label=f"d = {_d:2d}   (gap D-d = {_D - _d:2d},  std≈{_std:.3f})",
        )

    ax_s8.set(
        xlabel=r"$t$  (log)",
        ylabel=r"$p(t \mid u)$",
        title=(
            f"Posterior sharpness at ambient D = {_D}  —  "
            f"concentration degrades as d approaches D"
        ),
    )
    ax_s8.grid(alpha=0.3, which="both")
    ax_s8.legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig_s8.tight_layout()
    fig_s8
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## 9. Takeaways

    Three lessons the widgets above land:

    **1 — Noise-blind isn't naive gradient descent.**
    The autonomous field $f^*(u)$ decomposes into **Natural Gradient**
    $\bar\lambda(u)\,\nabla E_\text{marg}(u)$, a **Transport Correction**, and a
    **Linear Drift** $\bar c_\text{scale}(u)\,u$ (§4). The first term is a
    *Riemannian* descent where $\bar\lambda(u)$ acts as a conformal
    preconditioner that exactly cancels the $1/b(t)^2$ singularity of
    $\nabla E_\text{marg}$ (§1). Without that preconditioning, the well at
    every data point would make any descent algorithm diverge.

    **2 — Concentration of $p(t\mid u)$ does the heavy lifting.**
    In high ambient dimension (§5) or low intrinsic dimension (§8), the
    posterior collapses to a Dirac, the Transport Correction vanishes, and
    $f^*(u) \approx \bar\lambda(u)\,\nabla E_\text{marg}(u) + \bar c_\text{scale}(u)\,u$.
    The rate is $O(1/\sqrt{D - d})$ (App. B, Lemma 6) — so natural image data
    ($D \gtrsim 10^3$, $d \sim 10$) sits deep in the concentration regime,
    which is why noise-blind sampling works on real data (§7).

    **3 — Parameterization, not $t$-conditioning, decides stability.**
    The sampler gain $\nu(t) = (\dot b a - \dot a b)/(ad - bc)$ (Eq. 63)
    diverges as $1/\sqrt t$ for noise-prediction on the DDPM $\sqrt t$
    schedule, is bounded for velocity (FM), and is self-cancelled by
    exponentially-decaying error for signal-prediction (EDM). §3's challenge
    showed you can "save" noise-prediction by changing the schedule to
    $b(t) = t^k$ with $k \ge 1$ — which means abandoning DDPM itself.

    ### What each section demonstrated

    | § | Content | Concept |
    |---|---|---|
    | 1 | $\\|\nabla E_\text{marg}\\|$ singularity along a ring slice | the mystery |
    | 2 | closed-form $f^*(u)$ quiver, 9 schedule × param combos | the autonomous field |
    | 3 | $\|\nu(t)\|$ log-log + custom-$k$ challenge | the stability criterion |
    | 4 | three-term decomposition at a clicked point _(custom)_ | the cancellation |
    | 5 | $p(t \mid u)$ sharpens as $D$ grows | the concentration |
    | 6 | FM-Blind vs FM-Cond on 2D ring with trained MLPs | proof of concept |
    | 7 | FM-Blind ≈ FM-Cond on MNIST with trained U-Nets | the payoff |
    | 8 | $p(t \mid u)$ broadens as intrinsic $d$ approaches $D$ _(custom)_ | fragility |

    ### References

    1. Sahraee-Ardakan, Delbracio, Milanfar — *The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning*, arXiv:2602.18428 (2026). **The paper this notebook brings to life.**
    2. Sun et al. — *A Geometric Framework for Autonomous Generation* (2025). Cited by the paper for the CIFAR-10 FIDs in Table 3 (DDIM-Blind: 40.90 | FM-Blind: 2.61 | uEDM-Blind: 2.23) — not reproduced here; the CPU execution path can't fit CIFAR-scale U-Net training.
    3. Wang & Du — *Equilibrium Matching: Generation via Autonomous Energy-Based Models* (2025). The EqM framework the paper generalizes.
    4. Kadkhodaie, Simoncelli, et al. — *Autonomous Diffusion: Why Noise Conditioning is Optional* (2026). Concurrent work the paper discusses.

    ### Custom extensions recap

    Three contributions beyond the paper:
    - **§4** — three-term decomposition as clickable arrows. Paper states Eq. 14 but doesn't visualize.
    - **§3** — custom $b(t) = t^k$ schedule slider. Lets the reader empirically find the $k$ that saves noise-prediction.
    - **§8** — fragility probe varying intrinsic $d$ at fixed $D$. Paper's theory predicts this but doesn't demonstrate.
    """
    )
    return


if __name__ == "__main__":
    app.run()
