"""Score the forecasts written by sample.py."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dssd import metrics as M
from dssd.utils import parse_args


def main():
    args, cfg = parse_args(__doc__)
    run = Path(cfg.output_dir) / cfg.method
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rgb, fields = cfg.channels == 3, cfg.data.value_range == "field"

    scores, counts = defaultdict(list), 0
    for path in tqdm(sorted((run / "samples").glob("*.npz"))):
        data = np.load(path)
        pred, target = (torch.from_numpy(data[k]).to(device).double()[None] for k in ("pred", "target"))

        scores["crps"].append(M.crps(pred, target))
        scores["energy_score"].append(M.energy_score(pred, target))
        scores["temporal_variogram"].append(M.temporal_variogram(pred, target))
        if rgb:
            # Robot videos are scored by the best of K samples.
            truth = target[:, None].expand_as(pred)
            scores["mse"].append(((pred - truth) ** 2).flatten(2).mean(2).amin(1))
            scores["psnr"].append(M.psnr(pred, truth).mean(2).amax(1))
            scores["ssim"].append(M.ssim(pred, truth).mean(2).amax(1))
        else:
            scores["mse"].append(((pred.mean(1) - target) ** 2).flatten(1).mean(1))
            for mode in ("avg", "max"):
                scores[f"crps_w8_{mode}"].append(M.pooled_crps(pred, target, mode, nonnegative=fields))
            counts = counts + M.csi_counts(pred, target, cfg.csi_thresholds)

    result = {name: torch.cat(values).nanmean().item() for name, values in scores.items()}
    result["rmse"] = result.pop("mse") ** 0.5
    if not rgb:
        result["csi_w5"] = M.csi(counts).item()
    print(json.dumps(result, indent=2))
    (run / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
