"""Stage 1: train the frame-wise VAE."""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dssd.data import FrameDataset
from dssd.utils import infinite_loader, parse_args, seed_everything
from dssd.vae import AutoencoderKL, PatchDiscriminator


def main():
    args, cfg = parse_args(__doc__)
    opt = cfg.vae
    seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loader = infinite_loader(FrameDataset(split="train", **cfg.data), opt.batch_size)
    vae = AutoencoderKL(cfg.channels).to(device)
    ema = copy.deepcopy(vae).requires_grad_(False)
    disc = PatchDiscriminator(cfg.channels).to(device)
    logvar = torch.nn.Parameter(torch.zeros((), device=device))
    opt_g = torch.optim.Adam([*vae.parameters(), logvar], lr=opt.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=opt.lr, betas=(0.5, 0.9))
    last_layer = vae.decoder[-1].weight

    progress = tqdm(range(opt.steps))
    for step in progress:
        x = next(loader).to(device)
        use_gan = step >= opt.gan_start

        recon, kl = vae(x)
        l1 = (x - recon).abs()
        nll = (l1 / logvar.exp() + logvar).sum() / len(x)
        loss = nll + opt.kl_weight * kl
        if use_gan:
            # Balance the adversarial and reconstruction gradients at the last layer.
            disc.requires_grad_(False)
            adv = -disc(recon).mean()
            grad_nll, = torch.autograd.grad(nll, last_layer, retain_graph=True)
            grad_adv, = torch.autograd.grad(adv, last_layer, retain_graph=True)
            loss = loss + (grad_nll.norm() / (grad_adv.norm() + 1e-4)).clamp(max=1e4) * adv
            disc.requires_grad_(True)
        opt_g.zero_grad()
        loss.backward()
        opt_g.step()

        if use_gan:
            loss_d = (F.relu(1 - disc(x)).mean() + F.relu(1 + disc(recon.detach())).mean()) / 2
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

        decay = min(opt.ema_decay, (step + 2) / (step + 11))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), vae.parameters()):
                p_ema.lerp_(p, 1 - decay)

        if step % 50 == 0:
            progress.set_postfix(l1=f"{l1.mean().item():.4f}", kl=f"{kl.item():.1f}")
        if (step + 1) % opt.save_every == 0 or step + 1 == opt.steps:
            Path(opt.ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(ema.state_dict(), opt.ckpt)


if __name__ == "__main__":
    main()
