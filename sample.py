"""Generate an ensemble of forecasts for every test clip."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dssd.data import VideoDataset, to_metric_space
from dssd.utils import build_model, load_vae, parse_args, seed_everything


@torch.no_grad()
def main():
    args, cfg = parse_args(__doc__)
    opt = cfg.sample
    seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(cfg.output_dir) / cfg.method
    out = run / "samples"
    out.mkdir(parents=True, exist_ok=True)

    dataset = VideoDataset(split="test", max_clips=opt.max_clips, **cfg.data)
    vae = load_vae(cfg.vae.ckpt, cfg.channels, device)
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))

    n, m = cfg.data.num_observed, cfg.data.num_future
    for i, video in enumerate(tqdm(DataLoader(dataset, batch_size=1))):
        observed = vae.encode(video[:, :n].to(device))
        forecasts = []
        for k in torch.arange(opt.ensemble_size).split(opt.batch_size):
            latent = model.sample(observed.expand(len(k), -1, -1, -1, -1), m, opt.ddim_steps)
            forecasts.append(vae.decode(latent).cpu())
        np.savez(out / f"{i:05d}.npz",
                 pred=to_metric_space(torch.cat(forecasts), cfg.data.value_range).numpy(),
                 target=to_metric_space(video[0, n:], cfg.data.value_range).numpy())


if __name__ == "__main__":
    main()
