"""Video clips stored as ``{root}/{split}.npy``.

Layouts: ``tchw`` (N, T, C, H, W), ``thwc`` (N, T, H, W, C), ``thw`` (N, T, H, W).
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class VideoDataset(Dataset):
    """Return the first ``num_observed + num_future`` frames as (T, C, H, W).

    ``value_range="image"`` maps [0, 255] to [-1, 1]; ``"field"`` divides by 4.
    """

    def __init__(self, root, split, layout, value_range, num_observed, num_future, max_clips=None):
        self.clips = np.load(Path(root) / f"{split}.npy", mmap_mode="r")
        self.layout, self.value_range = layout, value_range
        self.num_frames = num_observed + num_future
        self.length = min(len(self.clips), max_clips or len(self.clips))

    def __len__(self):
        return self.length

    def load(self, clip, frames):
        x = torch.from_numpy(np.array(self.clips[clip, frames], dtype=np.float32))
        if self.layout == "thwc":
            x = x.permute(0, 3, 1, 2)
        elif self.layout == "thw":
            x = x[:, None]
        return x / 127.5 - 1 if self.value_range == "image" else x / 4

    def __getitem__(self, i):
        return self.load(i, slice(0, self.num_frames))


class FrameDataset(VideoDataset):
    """Individual frames for VAE training."""

    def __len__(self):
        return self.length * self.clips.shape[1]

    def __getitem__(self, i):
        clip, frame = divmod(i, self.clips.shape[1])
        return self.load(clip, slice(frame, frame + 1))[0]


def to_metric_space(video, value_range):
    """Map images back to [0, 255]; normalized fields are scored as they are."""
    return (video.clamp(-1, 1) + 1) * 127.5 if value_range == "image" else video
