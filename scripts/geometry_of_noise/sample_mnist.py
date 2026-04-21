"""Quick sampler — load the trained MNIST U-Nets and render a sample grid.

Loads artifacts/geometry_of_noise/checkpoints/unet_fm_{blind,cond}_mnist.pt
and saves a 2×16 grid comparison to artifacts/geometry_of_noise/figures/
mnist_sample_grid.png. CPU-only; takes under 10 s.

Run from repo root after train_mnist.py has completed:
    uv run python scripts/geometry_of_noise/sample_mnist.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Re-import the UNet class from the training script so we stay in sync
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_mnist import UNet


@torch.no_grad()
def sample(model: UNet, n: int = 16, steps: int = 100, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    u = torch.randn(n, 1, 28, 28)
    dt = 1.0 / steps
    for i in range(steps):
        t_val = 1.0 - i * dt
        t = torch.full((n,), t_val)
        v = model(u, t)
        u = u - v * dt
    x = ((u + 1.0) / 2.0).clamp(0, 1).numpy()
    return x.reshape(n, 28, 28)


def main() -> None:
    ckpt_dir = Path("artifacts/geometry_of_noise/checkpoints")
    fig_dir = Path("artifacts/geometry_of_noise/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 16, figsize=(16, 2.4))
    for row, (name, cond, label) in enumerate([
        ("unet_fm_blind_mnist", False, "FM-Blind"),
        ("unet_fm_cond_mnist", True, "FM-Cond"),
    ]):
        model = UNet(cond=cond).eval()
        model.load_state_dict(torch.load(ckpt_dir / f"{name}.pt", weights_only=True))
        imgs = sample(model, n=16, steps=100, seed=0)
        for col in range(16):
            ax = axes[row, col]
            ax.imshow(imgs[col], cmap="gray_r", vmin=0, vmax=1)
            ax.axis("off")
        axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=30, fontsize=11)

    fig.suptitle("MNIST samples — tiny U-Net noise-blind vs conditioned", fontsize=12)
    fig.tight_layout()
    out = fig_dir / "mnist_sample_grid.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
