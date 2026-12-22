# Dynamical State-Space Diffusion for Spatiotemporal Prediction

**ICLR 2027** | [Paper](https://arxiv.org/abs/2611.06652) | [Project page](https://dsba-lab.github.io/DSSD/)

Official PyTorch implementation of **DSSD**.

Woojun Lee\*, Hankyeol Kim\*, Pilsung Kang† (Seoul National University)

![DSSD forward process](docs/assets/dssd.png)

Video diffusion models usually corrupt every future frame with independent noise. DSSD instead
learns the temporal structure of the corruption. A small state-space model, with learned decay
rates and frequencies, defines how frames are correlated, and the Cholesky factor of its
stationary covariance mixes both the signal and the noise over time. This operator is causal and
invertible, keeps every frame at the noise level of the diffusion schedule, and adds only 18
parameters to the denoiser.

## Installation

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

The baselines share the denoiser and differ only in the temporal operator. They use a constant
learning rate.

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
