"""Configuration, data loading and model construction shared by the scripts."""

import argparse
import random

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .diffusion import DynamicalDiffusion
from .dynamics import build_dynamics
from .unet import VideoUNet
from .vae import AutoencoderKL


def parse_args(description, **options):
    """Parse ``config.yaml [--option value] [key=value ...]``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config")
    for name, default in options.items():
        parser.add_argument(f"--{name}", default=default, required=default is None)
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. method=dydiff")
    args = parser.parse_intermixed_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    return args, cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def infinite_loader(dataset, batch_size, num_workers=4):
    loader = DataLoader(dataset, batch_size, shuffle=True, drop_last=True,
                        num_workers=num_workers, pin_memory=True)
    while True:
        yield from loader


def load_vae(path, channels, device):
    vae = AutoencoderKL(channels)
    vae.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return vae.to(device).eval().requires_grad_(False)


def build_model(cfg):
    dynamics = build_dynamics(cfg.method, **cfg.dynamics.get(cfg.method, {}))
    return DynamicalDiffusion(VideoUNet(), dynamics, eta=cfg.dynamics.eta)
