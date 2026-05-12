# SCDM

SCDM is a Spiking Continual Dynamic Mixture model for the legacy CUGM/DEGM
continual generative experiments. It keeps the dynamic expansion graph idea from
CUGM and replaces each generative component with an FSVAE-style spiking node.

- LIF spike activations with surrogate gradients.
- BernoulliSTBP posterior and prior latent spikes.
- Scheduled sampling for the autoregressive prior.
- PSP-MMD plus reconstruction loss as the node objective.
- Base/specific node expansion and edge weights from CUGM.
- A convolutional `conv32` backbone for 32x32 RGB experiments, aligned with the
  ANN ConvVAE/FSVAE pattern.

## Install

```bash
pip install -r requirements.txt
```

## Quick Check

```bash
python -m pytest tests -q
python train.py --list-presets
```

## Presets

The presets preserve the legacy CUGM experiment shape where possible:

- `epochs=500`
- `batch_size=64`
- `lr=1e-4`
- `hidden_dim=200`
- `latent_dim=100`
- legacy evaluation reference `L=5000`

The original ANN ELBO/IWELBO objectives and thresholds are kept as metadata in
`configs/legacy_cugm_presets.json`. The active SCDM objective is
`reconstruction + PSP-MMD`, so the active expansion threshold is on the SNN loss
scale rather than the ANN ELBO/IWELBO scale.

For 28x28 MNIST/Fashion/COFMI tasks, presets use the original CUGM MLP backbone.
For CIFAR10/SVHN/MSFIR 32x32 RGB tasks, presets use `conv32` by default.

## Training Commands

Split MNIST:

```bash
python train.py --preset split-mnist-spiking --download
```

Split Fashion-MNIST:

```bash
python train.py --preset split-fashion-spiking --download
```

Original four-domain CUGM order:

```bash
python train.py --preset cugm-cross-domain --download
```

COFMI:

```bash
python train.py --preset cofmi --data-root data --download
```

MSFIR-style 32x32 RGB:

```bash
python train.py --preset msfir --download
```

CIFAR10 variants:

```bash
python train.py --preset cifar10 --download
python train.py --preset split-cifar10 --download
python train.py --preset msfir-cifar --download
```

Quick CPU smoke run:

```bash
python train.py --preset split-mnist-spiking --epochs 1 --batch-size 8 --device cpu
```

## Outputs

Each run writes `resolved_config.json`, `evaluation.json`,
`expansion_history.json`, and an append-only JSONL node expansion log
`expansion.log` under `--output-dir`. The log records run start/end, every
base/specific node creation event, novelty scores, edge weights, reference
bound updates, and checkpoint paths.

By default, training writes readable `.pth` checkpoints under
`<output-dir>/checkpoints` every 25 epochs, at each task completion, and once at
the final state. Example names:

```text
split-mnist-spiking-task01-mnist-0-1-epoch0025.pth
split-mnist-spiking-task01-mnist-0-1-complete-epoch0500.pth
split-mnist-spiking-final.pth
```

Checkpoint options:

```bash
python train.py --preset cofmi --checkpoint-every 25 --download
python train.py --preset cofmi --checkpoint-dir runs/cofmi/checkpoints --run-name cofmi-scdm --download
python train.py --preset cofmi --checkpoint-every 0 --download
python train.py --preset cofmi --expansion-log runs/cofmi/expansion.log --download
```

## Evaluation Scale

The final evaluation follows the paper's reconstruction metric scale:

- `mse`: average per-image squared L2 reconstruction error.
- `ssim`: per reconstructed image, then averaged over the test set.
- `psnr`: per reconstructed image, then averaged over the test set.

The training log field `fsvae_recon_per_pixel` is the SNN optimization loss
scale. Use `paper_mse` or the final evaluation `mse` for paper comparison.

## Preset Map

| Preset | Tasks | Legacy source |
| --- | --- | --- |
| `split-mnist-spiking` | MNIST classes `(0,1)` ... `(8,9)` | `DMix_IVAE_5MNIST.py`, `FiveRun_DMix_IWELBO50_MNIST.py` |
| `split-fashion-spiking` | Fashion-MNIST classes `(0,1)` ... `(8,9)` | `DMix_IVAE_5Fashion.py`, `FiveRun_DMix_IWELBO50_Fashion.py` |
| `cugm-cross-domain` | MNIST, Fashion, inverse MNIST, inverse Fashion | `data_hand.py` |
| `cofmi` | Caltech101, Omniglot, Fashion, MNIST, inverse Fashion | `DMix_IVAE_5Weighted_CrossDomain.py` |
| `cofmi-4` | MNIST, Fashion, Caltech101, Omniglot | `DMix_IVAE_CrossDomain_Long4Tasks.py` |
| `msfir` | MNIST32, SVHN, Fashion32, inverse Fashion32, rotated MNIST32 | PyTorch CUGM runner |
| `msfir-legacy` | MNIST32, SVHN, Fashion32, inverse Fashion32, inverse MNIST32 | `BatchEnsemble_Student_FiveTasks.py` |
| `cifar10` / `split-cifar10` | CIFAR10 single task or five two-class tasks | RGB legacy utilities |

## Layout

- `scdm/`: model package.
- `scdm/data.py`: MNIST/Fashion/CIFAR10/SVHN/COFMI/MSFIR benchmark builders.
- `scdm/presets.py`: legacy CUGM experiment presets.
- `train.py`: CLI runner.
- `configs/legacy_cugm_presets.json`: preset reference.
- `tests/`: CPU smoke tests.
