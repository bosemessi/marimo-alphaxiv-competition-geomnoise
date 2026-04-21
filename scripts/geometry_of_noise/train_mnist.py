"""Offline training — Flow Matching blind vs conditioned on MNIST (small U-Net).

Trains two small conv U-Nets (~470k params each, ~1.9 MB fp32) as FM-velocity
denoisers on the 28×28 MNIST pixel grid. Saves state_dicts to
artifacts/geometry_of_noise/checkpoints/{unet_fm_blind_mnist,unet_fm_cond_mnist}.pt.
The notebook's live path loads + samples only; it never trains.

The conditioned variant concatenates t as a broadcasted second channel, so both
variants share the same U-Net skeleton with a 1-or-2 channel first conv.

Training auto-detects MPS (Apple Silicon GPU) / CUDA / CPU. Training-time device
is NOT part of the submission's CPU-only constraint — the shipped checkpoint is
device-agnostic and the notebook always loads + samples on CPU.

Wall-clock estimates per model, 25 epochs, batch 128:
    MPS  :   ~2–3 min        (Apple Silicon)
    CUDA :   <1 min          (modern GPU)
    CPU  :   30–60 min       (slow; MPS strongly preferred)

Run from repo root:
    uv run python scripts/geometry_of_noise/train_mnist.py
"""
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


class UNet(nn.Module):
    """Tiny U-Net for 28×28 grayscale. cond=True concats t as an extra channel."""

    def __init__(self, cond: bool, base: int = 32):
        super().__init__()
        self.cond = cond
        in_ch = 2 if cond else 1

        # Encoder blocks
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=1), nn.SiLU(),
        )
        self.down1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.SiLU(),
        )
        self.down2 = nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)
        self.mid = nn.Sequential(
            nn.Conv2d(base * 4, base * 4, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base * 4, base * 4, 3, padding=1), nn.SiLU(),
        )

        # Decoder blocks — each upsamples then concats the skip connection
        self.up1 = nn.Conv2d(base * 4, base * 2, 3, padding=1)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base * 4, base * 2, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.SiLU(),
        )
        self.up2 = nn.Conv2d(base * 2, base, 3, padding=1)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base * 2, base, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=1), nn.SiLU(),
        )
        self.out = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, u: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # u: (B, 1, 28, 28); t: (B,) or (B, 1)
        if self.cond:
            if t.ndim == 1:
                t = t.view(-1, 1, 1, 1).expand(-1, 1, u.shape[-2], u.shape[-1])
            elif t.ndim == 2:
                t = t.view(-1, 1, 1, 1).expand(-1, 1, u.shape[-2], u.shape[-1])
            u = torch.cat([u, t], dim=1)

        # encoder
        e1 = self.enc1(u)                                      # (B, 32, 28, 28)
        d1 = self.down1(e1)                                    # (B, 64, 14, 14)
        e2 = self.enc2(d1)                                     # (B, 64, 14, 14)
        d2 = self.down2(e2)                                    # (B, 128, 7, 7)
        m = self.mid(d2)                                       # (B, 128, 7, 7)
        # decoder w/ skip connections
        u1 = F.interpolate(m, scale_factor=2, mode="nearest")
        u1 = self.up1(u1)                                      # (B, 64, 14, 14)
        u1 = self.dec1(torch.cat([u1, e2], dim=1))             # (B, 64, 14, 14)
        u2 = F.interpolate(u1, scale_factor=2, mode="nearest")
        u2 = self.up2(u2)                                      # (B, 32, 28, 28)
        u2 = self.dec2(torch.cat([u2, e1], dim=1))             # (B, 32, 28, 28)
        return self.out(u2)                                    # (B, 1, 28, 28)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_mnist_loader(batch_size: int = 128) -> DataLoader:
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: 2 * x - 1),  # [0,1] → [-1,1]
    ])
    ds = datasets.MNIST("./data_cache", train=True, download=True, transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)


def train_one(
    cond: bool, out_path: Path, epochs: int = 25, bs: int = 128, lr: float = 2e-4, seed: int = 0
) -> None:
    torch.manual_seed(seed)
    device = pick_device()
    loader = get_mnist_loader(batch_size=bs)

    model = UNet(cond=cond).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  [{out_path.name}] cond={cond}  device={device}  params={n_params:,}")

    t0 = time.perf_counter()
    for epoch in range(epochs):
        losses: list[float] = []
        pbar = tqdm(
            loader,
            desc=f"  epoch {epoch + 1:2d}/{epochs}",
            leave=False,
            dynamic_ncols=True,
        )
        for x, _ in pbar:
            x = x.to(device)                              # (B, 1, 28, 28)
            eps = torch.randn_like(x)
            t = torch.rand(x.shape[0], 1, device=device)
            u = (1.0 - t.view(-1, 1, 1, 1)) * x + t.view(-1, 1, 1, 1) * eps
            target = eps - x
            pred = model(u, t.squeeze(-1))
            loss = F.mse_loss(pred, target)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.detach().item())
            pbar.set_postfix(loss=f"{losses[-1]:.3f}")
        pbar.close()
        elapsed = time.perf_counter() - t0
        mean_loss = sum(losses) / len(losses)
        print(
            f"  [{out_path.name}] epoch {epoch + 1:2d}/{epochs}  "
            f"mean-loss {mean_loss:.4f}  ({elapsed:5.1f}s cumulative)"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save on CPU so the shipped checkpoint is device-agnostic
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  -> saved {out_path}  ({size_mb:.2f} MB)")


def main() -> None:
    out_dir = Path("artifacts/geometry_of_noise/checkpoints")
    for name, cond in [("unet_fm_blind_mnist", False), ("unet_fm_cond_mnist", True)]:
        print(f"\n=== training {name} ===")
        train_one(cond=cond, out_path=out_dir / f"{name}.pt")


if __name__ == "__main__":
    main()
