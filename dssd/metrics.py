"""Probabilistic forecast metrics.

``pred`` is an ensemble of shape (B, K, T, C, H, W) and ``target`` has shape
(B, T, C, H, W). Unless noted, functions return one value per example.
"""

import torch
import torch.nn.functional as F


def crps_map(pred, target):
    """Finite-ensemble (PWM) CRPS at every pixel."""
    k = pred.shape[1]
    error = (pred - target[:, None]).abs().mean(1)
    if k == 1:
        return error
    rank = 2 * torch.arange(k, device=pred.device, dtype=pred.dtype) - k + 1
    spread = torch.einsum("k,bk...->b...", rank, pred.sort(dim=1).values)
    return error - spread / (k * (k - 1))


def crps(pred, target):
    return crps_map(pred, target).flatten(1).mean(1)


def pooled_crps(pred, target, mode, nonnegative=False, size=8, stride=2):
    """CRPS after spatial pooling.

    ``nonnegative`` keeps only windows whose targets are all nonnegative (used
    for Turbulence); an example without such a window in some frame is NaN.
    """
    pool = F.avg_pool2d if mode == "avg" else F.max_pool2d

    def pooled(x):
        return pool(x.flatten(0, -4), size, stride).unflatten(0, x.shape[:-3])

    score = crps_map(pooled(pred), pooled(target))
    if not nonnegative:
        return score.flatten(1).mean(1)
    valid = F.max_pool2d(-target.flatten(0, 1), size, stride).unflatten(0, target.shape[:2]) <= 0
    return ((score * valid).sum((-2, -1)) / valid.sum((-2, -1))).flatten(1).mean(1)


def energy_score(pred, target):
    pred, target = pred.flatten(2), target.flatten(1)
    scale = pred.shape[-1] ** 0.5
    error = (pred - target[:, None]).norm(dim=-1).mean(1)
    return (error - torch.cdist(pred, pred).mean((1, 2)) / 2) / scale


def temporal_variogram(pred, target, max_lag=4, power=0.5):
    scores = []
    for lag in range(1, min(max_lag, target.shape[1] - 1) + 1):
        true = (target[:, lag:] - target[:, :-lag]).abs() ** power
        mean = ((pred[:, :, lag:] - pred[:, :, :-lag]).abs() ** power).mean(1)
        scores.append(((true - mean) ** 2).flatten(1).mean(1))
    return torch.stack(scores).mean(0)


def csi_counts(pred, target, thresholds, window=5):
    """Return TP, FP and FN with shape (3, thresholds, T, C), summed over the batch."""
    def events(x, threshold):
        hit = (x >= threshold).to(x.dtype).flatten(0, -4)
        return F.max_pool2d(hit, window, window // 2, window // 2).unflatten(0, x.shape[:-3])

    counts = []
    for threshold in thresholds:
        p, y = events(pred, threshold), events(target, threshold)[:, None]
        counts.append(torch.stack([(m).sum((0, 1, -2, -1)) for m in (p * y, p * (1 - y), (1 - p) * y)]))
    return torch.stack(counts, dim=1)


def csi(counts):
    """Average TP / (TP + FP + FN) over cells that contain an event."""
    total = counts.sum(0)
    return (counts[0] / total)[total > 0].mean()


def psnr(x, y, data_range=255):
    """Per-frame PSNR over (C, H, W)."""
    mse = (x - y).pow(2).mean((-3, -2, -1)) / data_range ** 2
    return -10 * torch.log10(mse + 1e-8)


def ssim(x, y, data_range=255, size=11, sigma=1.5):
    """Per-frame SSIM over (C, H, W) with a Gaussian window."""
    shape, c = x.shape[:-3], x.shape[-3]
    x, y = x.flatten(0, -4), y.flatten(0, -4)
    g = torch.arange(size, device=x.device, dtype=x.dtype) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = torch.outer(g, g).expand(c, 1, size, size)

    def blur(z):
        return F.conv2d(z, kernel, groups=c)

    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    value = (2 * mx * my + c1) * (2 * cov + c2) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return value.mean((-3, -2, -1)).view(shape)
