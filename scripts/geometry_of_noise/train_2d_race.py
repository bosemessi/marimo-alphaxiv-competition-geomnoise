"""Offline training — Flow Matching blind vs conditioned on a 2D ring.

Trains two small MLPs (~8k params each) to predict the FM velocity target
v = eps - x, one with t-conditioning and one without. Saves state_dicts to
artifacts/geometry_of_noise/checkpoints/{fm_blind,fm_cond}.pt for §6 of the
notebook to load and sample from. CPU-only, ~1 min per model on a laptop.

Run from repo root:
    uv run python scripts/geometry_of_noise/train_2d_race.py
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class MLP2D(nn.Module):
    """Tiny FM-velocity net on 2D. Set cond=True to concatenate t as an extra input."""

    def __init__(self, cond: bool, hidden: int = 64, depth: int = 3):
        super().__init__()
        self.cond = cond
        in_dim = 3 if cond else 2
        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(depth):
            layers.extend([nn.Linear(dim, hidden), nn.SiLU()])
            dim = hidden
        layers.append(nn.Linear(dim, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, u: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.cond:
            if t.ndim == 1:
                t = t.unsqueeze(-1)
            x = torch.cat([u, t], dim=-1)
        else:
            x = u
        return self.net(x)


def sample_ring_batch(bs: int, rng: np.random.Generator) -> torch.Tensor:
    theta = rng.uniform(0.0, 2.0 * np.pi, size=bs)
    return torch.tensor(
        np.stack([np.cos(theta), np.sin(theta)], axis=-1), dtype=torch.float32
    )


def train_one(
    cond: bool, out_path: Path, steps: int = 20000, bs: int = 256, lr: float = 1e-3, seed: int = 0
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLP2D(cond=cond)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    t0 = time.perf_counter()
    for step in range(steps):
        x = sample_ring_batch(bs, rng)
        eps = torch.randn_like(x)
        t = torch.rand(bs, 1)
        u = (1.0 - t) * x + t * eps                 # FM schedule
        target = eps - x                             # velocity target
        pred = model(u, t.squeeze(-1))
        loss = ((pred - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 2000 == 0 or step == steps - 1:
            elapsed = time.perf_counter() - t0
            print(f"  [{out_path.name}] step {step:5d}  loss {float(loss):.5f}  ({elapsed:5.1f}s)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    size_kb = out_path.stat().st_size / 1024
    print(f"  -> saved {out_path}  ({size_kb:.1f} KB)")


def main() -> None:
    out_dir = Path("artifacts/geometry_of_noise/checkpoints")
    for name, cond in [("fm_blind", False), ("fm_cond", True)]:
        print(f"\n=== training {name}  (cond={cond}) ===")
        train_one(cond=cond, out_path=out_dir / f"{name}.pt")


if __name__ == "__main__":
    main()
