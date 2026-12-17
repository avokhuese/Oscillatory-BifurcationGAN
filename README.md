# Oscillatory BifurcationGAN (OB-GAN)

[![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs41060--026--01141--6-blue)](https://doi.org/10.1007/s41060-026-01141-6)

Synthetic time series that keep their oscillations and regime shifts. OB-GAN embeds **coupled phase oscillators** and **Hopf-bifurcation amplitude dynamics** in a GAN generator, so rhythmic and tipping-point behaviour is built into the model instead of having to be discovered by it.

This repository holds the model, six baselines and the full experimental pipeline (benchmark, ablation and training-dynamics studies) for the paper:

> A. Okhuese Victor and T. Ward. *OB-GAN: A Novel Approach to Modeling Oscillatory Latent Dynamics for Enhancing Realistic Time-Series Generation.* International Journal of Data Science and Analytics, Springer, 2026. [doi:10.1007/s41060-026-01141-6](https://doi.org/10.1007/s41060-026-01141-6)

## How it works

Each `OscillatoryBifurcationLayer` projects the hidden state onto *n* oscillators and evolves them step by step:

- **Phase** follows Kuramoto-style coupling: `dθ = ω + K·Σ sin(θ_j − θ_i)` with learnable natural frequencies `ω` and coupling matrix `K`.
- **Amplitude** follows the Hopf normal form: `dr = (μ − decay)·r − r³` with a learnable bifurcation parameter `μ`. When `μ` crosses zero, steady behaviour gives way to a stable oscillation.

The generator stacks a noise MLP, temporal convolutions and two oscillatory layers. The discriminator combines convolutional and bidirectional-LSTM features.

## Models

| Model | Type |
|---|---|
| **Oscillatory BifurcationGAN** | Proposed |
| Vanilla GAN, WGAN-GP | GAN baselines |
| TTS-GAN | Transformer/LSTM time-series GAN |
| SigWGAN | Signature-based Wasserstein GAN |
| sisVAE, VAE-GAN | Variational baselines |

Datasets: Jena climate (temperature), USDT–USD (OHLCV) and plant-sensor humidity. Metrics: FID, MMD, Wasserstein, JS divergence, KS, autocorrelation (ACF) and power-spectrum (PSD) similarity.

## Quick start

```bash
git clone https://github.com/avokhuese/Oscillatory-BifurcationGAN.git
cd Oscillatory-BifurcationGAN
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py --setup                  # prepare folders and data
python run.py --quick                  # short smoke run
python run.py                          # full benchmark
python run_ablation.py                 # component ablation
python run_training_analysis.py        # training-dynamics analysis
python generate_figures.py             # paper figures
```

Use the model directly:

```python
import torch
from config import config
from models import create_model

G, D = create_model("oscillatory_bifurcation_gan", n_features=3, seq_len=24, device=torch.device("cpu"))
samples = G(torch.randn(16, config.LATENT_DIM))   # (16, 24, 3)
```

## Repository layout

| File | Purpose |
|---|---|
| `config.py` | All hyperparameters (architecture, Hopf/oscillator parameters, training, metrics) |
| `models.py` | OB-GAN and baseline architectures, `create_model()` |
| `gan_framework.py`, `trainers.py` | Training loops with history tracking |
| `data_loader.py` | Dataset loading and windowing |
| `evaluation.py`, `metrics.py` | Fidelity metrics |
| `ablation_study.py`, `training_dynamics.py` | Ablation and training-dynamics studies |
| `visualizations.py`, `generate_figures.py` | Figures |
| `results/` | Outputs of an exploratory run on the humidity dataset only; see the paper for the full results |

## Results

The paper reports the full benchmark across all datasets. The files in `results/` come from a single exploratory humidity run and are kept for reproducibility; they are not the paper's headline results.

## The BifurcationGAN family

| Repository | What it contains |
|---|---|
| [Oscillatory-BifurcationGAN](https://github.com/avokhuese/Oscillatory-BifurcationGAN) | OB-GAN (coupled oscillators + Hopf dynamics), 6 baselines, ablation and training-dynamics studies |
| [Univariate-BifurcationGAN](https://github.com/avokhuese/Univariate-BifurcationGAN) | BifurcationGAN benchmark on 15 univariate aeon datasets, incl. a Diffusion-TS comparison |
| [Multivariate-BifurcationGAN](https://github.com/avokhuese/Multivariate-BifurcationGAN) | BifurcationGAN benchmark on 15 multivariate aeon datasets |
| [bifurcationGAN](https://github.com/avokhuese/bifurcationGAN) | Original exploratory notebook and pretrained weights |

## Citation

```bibtex
@article{okhuese2026obgan,
  title     = {OB-GAN: A Novel Approach to Modeling Oscillatory Latent Dynamics for Enhancing Realistic Time-Series Generation},
  author    = {Okhuese Victor, Alexander and Ward, Tomas},
  journal   = {International Journal of Data Science and Analytics},
  year      = {2026},
  publisher = {Springer},
  doi       = {10.1007/s41060-026-01141-6}
}
```

## Acknowledgements

Max Planck Institute for Biogeochemistry for the Jena climate data, and the PyTorch and scikit-learn communities.

## Commercial use

The code is released under the licence in this repository. For production use (hosted training, a maintained Python package, privacy/fidelity reporting, or a paid pilot on your own data), contact the author via the [GitHub profile](https://github.com/avokhuese).

Licence: CC0 1.0 (see `LICENSE`).
