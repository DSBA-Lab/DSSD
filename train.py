"""Stage 2: train the latent video diffusion model."""

import math
from pathlib import Path

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from dssd.data import VideoDataset
from dssd.utils import build_model, infinite_loader, load_vae, parse_args, seed_everything


def learning_rate(step, opt):
    """Cosine decay from lr to lr_min over decay_steps, then constant."""
    progress = min(step / opt.decay_steps, 1)
    return opt.lr_min + (opt.lr - opt.lr_min) * (1 + math.cos(math.pi * progress)) / 2


def main():
    args, cfg = parse_args(__doc__)
    opt = cfg.train
    seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.output_dir) / cfg.method
    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out / "config.yaml")

    loader = infinite_loader(VideoDataset(split="train", **cfg.data), opt.batch_size)
    vae = load_vae(cfg.vae.ckpt, cfg.channels, device)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)

    progress = tqdm(range(opt.steps))
    for step in progress:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, opt)
        optimizer.zero_grad()
        # Micro-batches trade speed for memory without changing the batch size.
        chunks = next(loader).to(device).split(opt.micro_batch_size)
        total = 0.0
        for video in chunks:
            latent = vae.encode(video, sample=True)
            observed, future = latent.split([cfg.data.num_observed, cfg.data.num_future], dim=1)
            loss = model.loss(observed, future) * len(video) / opt.batch_size
            loss.backward()
            total += loss.detach()
        optimizer.step()

        if step % 50 == 0:
            progress.set_postfix(loss=f"{total.item():.4f}")
        if (step + 1) % opt.save_every == 0 or step + 1 == opt.steps:
            torch.save(model.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
