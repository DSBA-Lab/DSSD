<div align="center">

<img src="docs/assets/mark.svg" width="64" alt="DSSD">

<h1>Dynamical State-Space Diffusion<br>for Spatiotemporal Prediction</h1>

<b>ICLR 2027</b> &nbsp;·&nbsp; Official PyTorch implementation

<b><a href="https://woojunlee.me">Woojun Lee</a><sup>&#42;</sup> &nbsp;&nbsp; <a href="https://uye01.github.io">Hankyeol Kim</a><sup>&#42;</sup> &nbsp;&nbsp; Pilsung Kang<sup>†</sup></b>

<a href="https://dsba.snu.ac.kr"><img src="docs/assets/dsba-logo.svg" width="22" height="22" alt="" align="absmiddle"> <b>DSBA Lab</b></a> &nbsp;·&nbsp; Seoul National University

<sub>* Equal contribution &nbsp;&nbsp; † Corresponding author</sub>

<b><a href="https://arxiv.org/abs/2611.06652">Paper</a></b> &nbsp;·&nbsp;
<b><a href="https://dsba-lab.github.io/DSSD/">Project page</a></b> &nbsp;·&nbsp;
<b><a href="#citation">Citation</a></b>

</div>

**TL;DR** Instead of adding independent noise to each frame, DSSD learns how noise correlates across
time. It adds just **18 parameters** and leaves the denoiser architecture unchanged.

<p align="center">
  <a href="https://dsba-lab.github.io/DSSD/#forecasts"><img src="docs/assets/turbulence-strip.png" width="100%" alt="DSSD forecasts of turbulence vertical velocity at t+1, 2, 3, 5, 7, 8, 9 and 11"></a>
  <br>
  <sub>DSSD forecasts of vertical velocity on Turbulence at t+1, 2, 3, 5, 7, 8, 9 and 11.
  <a href="https://dsba-lab.github.io/DSSD/#forecasts">Compare methods and datasets</a></sub>
</p>

## Method

At a given noise level, standard diffusion, DyDiff and DSSD weight signal and noise identically.
They differ in how the noise is correlated across frames:

| Method | Temporal correlation |
| --- | --- |
| Standard diffusion | None; every frame gets its own noise |
| DyDiff | Fixed exponential decay |
| **DSSD (Ours)** | Learned decay rates and frequencies |

DSSD's 18 parameters belong to the temporal operator, not the denoiser.
[Try the noise demo](https://dsba-lab.github.io/DSSD/#compare) or
[see the results](https://dsba-lab.github.io/DSSD/#results).

<details>
<summary><b>How the forward process works</b></summary>
<br>

![DSSD forward process](docs/assets/dssd.png)

A small state-space model defines how frames are correlated. The Cholesky factor of its stationary
covariance mixes both the signal and the noise over time. This operator is causal and invertible,
and keeps every frame at the noise level of the diffusion schedule.
[Step through it on the project page](https://dsba-lab.github.io/DSSD/#method).

</details>

## Installation

This repository is the official PyTorch implementation of DSSD.

```bash
git clone https://github.com/DSBA-Lab/DSSD.git && cd DSSD
pip install -r requirements.txt
```

## Usage

Each dataset has one config in `configs/`: `sevir`, `turbulence`, `bair` and `robonet`.
Set `data.root` to a folder containing `train.npy` and `test.npy`; `dssd/data.py` lists the array
layouts. Any config value can be overridden on the command line as `key=value`.

```bash
# 1. Train the frame-wise VAE
python train_vae.py configs/sevir.yaml

# 2. Train DSSD in the latent space of the frozen VAE
python train.py configs/sevir.yaml

# 3. Generate forecast ensembles for the test set
python sample.py configs/sevir.yaml

# 4. Compute metrics
python evaluate.py configs/sevir.yaml
```

The VAE is saved to `vae.ckpt`, and everything else to `outputs/<dataset>/<method>/`.
If you run out of GPU memory, lower `train.micro_batch_size`; the effective batch size stays the same.

`evaluate.py` reports CRPS, energy score, temporal variogram score and RMSE, plus pooled CRPS and
CSI for SEVIR and Turbulence, and PSNR and SSIM for BAIR and RoboNet. LPIPS and FVD need external
pretrained networks and are not included.

### Baselines

The baselines use the same denoiser architecture with a different temporal operator. Their learning
rate schedule also differs: the baselines keep it constant at `1e-4`, while DSSD decays it from
`1e-4` to `1e-5`.

```bash
python train.py configs/sevir.yaml method=dpm    train.lr_min=1e-4   # no temporal mixing
python train.py configs/sevir.yaml method=dydiff train.lr_min=1e-4   # fixed EMA (DyDiff)
```

Pass the same `method=` to `sample.py` and `evaluate.py`.

## Using the operator in your own model

`StateSpaceDynamics` does not depend on the rest of the code:

```python
import torch
from dssd import StateSpaceDynamics

dynamics = StateSpaceDynamics(num_modes=6)
gamma = torch.tensor([0.5, 0.9])              # dynamics level per example; 1 = no mixing

W = dynamics.matrix(gamma, 16)                # (2, 16, 16), lower triangular
H, G, B = dynamics.operators(gamma, 4, 12)    # 4 observed and 12 future frames

# mixed signal: H @ observed + G @ future
# mixed noise:  B @ noise
```

`DynamicalDiffusion` in `dssd/diffusion.py` wraps any denoiser called as `denoiser(noisy, t, observed)`.

## Code structure

```
dssd/
  dynamics.py    temporal operators (DSSD, DyDiff, DPM)
  diffusion.py   forward process, loss and DDIM sampler
  unet.py        video U-Net denoiser
  vae.py         frame-wise autoencoder
  data.py        datasets
  metrics.py     forecast metrics
```

## Citation

```bibtex
@inproceedings{lee2027dssd,
  title     = {Dynamical State-Space Diffusion for Spatiotemporal Prediction},
  author    = {Lee, Woojun and Kim, Hankyeol and Kang, Pilsung},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

This work builds on [Dynamical Diffusion](https://github.com/thuml/dynamical-diffusion). The U-Net
and VAE follow the designs of [Stable Video Diffusion](https://github.com/Stability-AI/generative-models)
and [Latent Diffusion](https://github.com/CompVis/latent-diffusion).

## License

This code is released under the [MIT License](LICENSE).
