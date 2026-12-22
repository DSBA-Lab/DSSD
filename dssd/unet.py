"""Video U-Net following the Stable Video Diffusion block design.

Each block applies a per-frame spatial layer, then a temporal layer, and blends
the two with a learned weight.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def zero_init(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class Blend(nn.Module):
    """Learned convex combination of the spatial and temporal branches."""

    def __init__(self, init=0.5):
        super().__init__()
        self.mix = nn.Parameter(torch.tensor([init]))

    def forward(self, spatial, temporal):
        alpha = self.mix.sigmoid()
        return alpha * spatial + (1 - alpha) * temporal


class ResBlock(nn.Module):
    """Residual block over frames (Conv2d) or over time (Conv3d)."""

    def __init__(self, in_ch, out_ch, emb_ch, conv=nn.Conv2d, kernel=3, padding=1):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = conv(in_ch, out_ch, kernel, padding=padding)
        self.emb = nn.Linear(emb_ch, out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = zero_init(conv(out_ch, out_ch, kernel, padding=padding))
        self.skip = nn.Identity() if in_ch == out_ch else conv(in_ch, out_ch, 1)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        emb = self.emb(F.silu(emb))
        if x.ndim == 5:  # (B, T, C) -> (B, C, T, 1, 1)
            emb = emb.transpose(1, 2)[..., None, None]
        else:
            emb = emb[..., None, None]
        h = self.conv2(F.silu(self.norm2(h + emb)))
        return self.skip(x) + h


class VideoResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_ch):
        super().__init__()
        self.spatial = ResBlock(in_ch, out_ch, emb_ch)
        self.temporal = ResBlock(out_ch, out_ch, emb_ch, nn.Conv3d, (3, 1, 1), (1, 0, 0))
        self.blend = Blend()

    def forward(self, x, emb, frames):
        x = self.spatial(x, emb)
        video = x.unflatten(0, (-1, frames)).transpose(1, 2)  # (B, C, T, H, W)
        mixed = self.temporal(video, emb.unflatten(0, (-1, frames)))
        return self.blend(video, mixed).transpose(1, 2).flatten(0, 1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x):
        q, k, v = (y.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for y in self.to_qkv(x).chunk(3, dim=-1))
        return self.to_out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj_in = nn.Linear(dim, 8 * dim)
        self.proj_out = nn.Linear(4 * dim, dim)

    def forward(self, x):
        x, gate = self.proj_in(x).chunk(2, dim=-1)
        return self.proj_out(x * F.gelu(gate))


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, pre_ff=False):
        super().__init__()
        layers = [Attention(dim, heads), Attention(dim, heads), FeedForward(dim)]
        if pre_ff:
            layers.insert(0, FeedForward(dim))
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in layers)

    def forward(self, x):
        for norm, layer in zip(self.norms, self.layers):
            x = x + layer(norm(x))
        return x


class VideoTransformer(nn.Module):
    """Spatial attention per frame, then temporal attention per location."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm = nn.GroupNorm(32, dim, eps=1e-6)
        self.proj_in = nn.Conv2d(dim, dim, 1)
        self.spatial = TransformerBlock(dim, heads)
        self.temporal = TransformerBlock(dim, heads, pre_ff=True)
        self.frame_emb = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))
        self.blend = Blend()
        self.proj_out = zero_init(nn.Conv2d(dim, dim, 1))

    def forward(self, x, frames):
        bt, c, h, w = x.shape
        s = self.spatial(self.proj_in(self.norm(x)).flatten(2).transpose(1, 2))  # (BT, HW, C)
        index = torch.arange(frames, device=x.device)
        t = s.unflatten(0, (-1, frames)) + self.frame_emb(timestep_embedding(index, c))[:, None]
        t = self.temporal(t.transpose(1, 2).flatten(0, 1))  # (BHW, T, C)
        t = t.unflatten(0, (-1, h * w)).transpose(1, 2).flatten(0, 1)
        return x + self.proj_out(self.blend(s, t).transpose(1, 2).reshape(bt, c, h, w))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Stage(nn.ModuleList):
    def forward(self, x, emb, frames):
        for layer in self:
            if isinstance(layer, VideoResBlock):
                x = layer(x, emb, frames)
            elif isinstance(layer, VideoTransformer):
                x = layer(x, frames)
            else:
                x = layer(x)
        return x


class VideoUNet(nn.Module):
    """Predict the mixed noise of the future frames given the observed frames."""

    def __init__(self, latent_ch=3, base_ch=64, ch_mult=(1, 2, 4, 4), num_blocks=2,
                 attn_factors=(1, 2, 4), heads=4):
        super().__init__()
        self.base_ch = base_ch
        emb_ch = 4 * base_ch
        self.time_emb = nn.Sequential(nn.Linear(base_ch, emb_ch), nn.SiLU(), nn.Linear(emb_ch, emb_ch))

        def block(in_ch, out_ch, factor):
            layers = [VideoResBlock(in_ch, out_ch, emb_ch)]
            if factor in attn_factors:
                layers.append(VideoTransformer(out_ch, heads))
            return layers

        # Input channels: noisy latents, clean latents and two frame masks.
        self.down = nn.ModuleList([Stage([nn.Conv2d(2 * latent_ch + 2, base_ch, 3, padding=1)])])
        ch, skips = base_ch, [base_ch]
        for level, mult in enumerate(ch_mult):
            for _ in range(num_blocks):
                self.down.append(Stage(block(ch, base_ch * mult, 2 ** level)))
                ch = base_ch * mult
                skips.append(ch)
            if level < len(ch_mult) - 1:
                self.down.append(Stage([Downsample(ch)]))
                skips.append(ch)

        self.mid = Stage([VideoResBlock(ch, ch, emb_ch), VideoTransformer(ch, heads),
                          VideoResBlock(ch, ch, emb_ch)])

        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            for i in range(num_blocks + 1):
                layers = block(ch + skips.pop(), base_ch * mult, 2 ** level)
                ch = base_ch * mult
                if level > 0 and i == num_blocks:
                    layers.append(Upsample(ch))
                self.up.append(Stage(layers))

        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(),
                                 zero_init(nn.Conv2d(ch, latent_ch, 3, padding=1)))

    def forward(self, noisy, t, observed):
        """noisy: (B, M, C, H, W), t: (B,), observed: (B, N, C, H, W)."""
        n, frames = observed.shape[1], observed.shape[1] + noisy.shape[1]
        x = torch.cat((torch.zeros_like(observed), noisy), dim=1)
        cond = torch.cat((observed, torch.zeros_like(noisy)), dim=1)
        masks = torch.zeros_like(x[:, :, :1]).repeat(1, 1, 2, 1, 1)
        masks[:, :n, 0] = 1  # observed frames
        masks[:, n, 1] = 1   # first future frame
        h = torch.cat((x, cond, masks), dim=2).flatten(0, 1)

        emb = self.time_emb(timestep_embedding(t.repeat_interleave(frames), self.base_ch))
        skips = []
        for stage in self.down:
            h = stage(h, emb, frames)
            skips.append(h)
        h = self.mid(h, emb, frames)
        for stage in self.up:
            h = stage(torch.cat((h, skips.pop()), dim=1), emb, frames)
        return self.out(h).unflatten(0, (-1, frames))[:, n:]
