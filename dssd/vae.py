"""Frame-wise KL autoencoder (Rombach et al., 2022) with 4x downsampling."""

import torch
import torch.nn.functional as F
from torch import nn


def norm(ch):
    return nn.GroupNorm(32, ch, eps=1e-6)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.norm1, self.conv1 = norm(in_ch), nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2, self.conv2 = norm(out_ch), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).flatten(2).transpose(1, 2).chunk(3, dim=-1)
        h = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(h.transpose(1, 2).reshape(x.shape))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class AutoencoderKL(nn.Module):
    """Encode and decode videos of shape (B, T, C, H, W) frame by frame."""

    scale = 0.18215

    def __init__(self, in_ch, latent_ch=3, base_ch=128, ch_mult=(1, 2, 4), num_blocks=2):
        super().__init__()
        ch = base_ch
        encoder = [nn.Conv2d(in_ch, ch, 3, padding=1)]
        for level, mult in enumerate(ch_mult):
            for _ in range(num_blocks):
                encoder.append(ResBlock(ch, base_ch * mult))
                ch = base_ch * mult
            if level < len(ch_mult) - 1:
                encoder.append(Downsample(ch))
        encoder += [ResBlock(ch, ch), AttnBlock(ch), ResBlock(ch, ch), norm(ch), nn.SiLU(),
                    nn.Conv2d(ch, 2 * latent_ch, 3, padding=1), nn.Conv2d(2 * latent_ch, 2 * latent_ch, 1)]

        decoder = [nn.Conv2d(latent_ch, latent_ch, 1), nn.Conv2d(latent_ch, ch, 3, padding=1),
                   ResBlock(ch, ch), AttnBlock(ch), ResBlock(ch, ch)]
        for level, mult in reversed(list(enumerate(ch_mult))):
            for _ in range(num_blocks + 1):
                decoder.append(ResBlock(ch, base_ch * mult))
                ch = base_ch * mult
            if level > 0:
                decoder.append(Upsample(ch))
        decoder += [norm(ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1)]

        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.Sequential(*decoder)

    def moments(self, images):
        mean, logvar = self.encoder(images).chunk(2, dim=1)
        return mean, logvar.clamp(-30, 20)

    def forward(self, images):
        """Reconstruct images from a posterior sample; also return the KL term."""
        mean, logvar = self.moments(images)
        recon = self.decoder(mean + (logvar / 2).exp() * torch.randn_like(mean))
        kl = 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar).sum() / len(images)
        return recon, kl

    @torch.no_grad()
    def encode(self, video, sample=False):
        mean, logvar = self.moments(video.flatten(0, 1))
        if sample:
            mean = mean + (logvar / 2).exp() * torch.randn_like(mean)
        return (mean * self.scale).unflatten(0, video.shape[:2])

    @torch.no_grad()
    def decode(self, latent):
        return self.decoder(latent.flatten(0, 1) / self.scale).unflatten(0, latent.shape[:2])


class PatchDiscriminator(nn.Sequential):
    """PatchGAN discriminator used only for VAE training."""

    def __init__(self, in_ch, base_ch=64, num_layers=3):
        layers = [nn.Conv2d(in_ch, base_ch, 4, 2, 1), nn.LeakyReLU(0.2)]
        ch = base_ch
        for i in range(1, num_layers + 1):
            out_ch = base_ch * min(2 ** i, 8)
            stride = 2 if i < num_layers else 1
            layers += [nn.Conv2d(ch, out_ch, 4, stride, 1, bias=False),
                       nn.BatchNorm2d(out_ch), nn.LeakyReLU(0.2)]
            ch = out_ch
        super().__init__(*layers, nn.Conv2d(ch, 1, 4, 1, 1))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0, 0.02)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1, 0.02)
