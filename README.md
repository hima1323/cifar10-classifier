# CIFAR-10 Image Classifier with Grad-CAM

[![CI](https://github.com/hima1323/cifar10-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/hima1323/cifar10-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
[![Streamlit app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hima1323-cifar10-classifier.streamlit.app/)

A clean, tested PyTorch project for CIFAR-10: a ResNet-18 and a small CNN baseline, a modern
training recipe (one-cycle learning rate, Cutout, MixUp/CutMix, label smoothing, mixed precision),
a full evaluation report (confusion matrix, per-class accuracy, most confident mistakes) and
**Grad-CAM** heatmaps that show *where* the network looks. A Streamlit demo lets anyone upload a
photo and see the prediction with its heatmap.

![Architecture](docs/figures/architecture.png)

## Highlights

- **Two models**: a CIFAR-style ResNet-18 (3 × 3 stem, no max-pool, zero-initialised residual
  branches, 11.2M parameters, 0.56 GMACs per image) and a VGG-style baseline (1.2M parameters,
  0.15 GMACs). ResNet-34 is included too.
- **Training recipe**: SGD with Nesterov momentum and a one-cycle schedule, no weight decay on
  BatchNorm and bias terms, label smoothing, random crop + flip, Cutout, optional AutoAugment
  (CIFAR-10 policy) or TrivialAugment, and batch-level MixUp / CutMix.
- **Runs anywhere**: CUDA (float16 AMP, channels-last, optional `torch.compile`), Apple Silicon (MPS)
  and CPU, chosen automatically.
- **Reproducible**: YAML configs with command-line overrides, seeding, `last.pt` / `best.pt`
  checkpoints with full optimiser and scheduler state, and `--resume`.
- **Explainable**: a small, hook-based Grad-CAM implementation with tests that check it really
  localises evidence.
- **Trustworthy probabilities**: expected calibration error, NLL and Brier score, a reliability
  diagram, and temperature scaling fitted on one half of the test set and checked on the other.
- **Robustness check**: accuracy under five corruptions (noise, blur, brightness, contrast,
  pixelation) at five severities, in the spirit of CIFAR-10-C, made on the fly with no extra download.
- **Quality**: 64 tests (models, augmentation, Grad-CAM, the whole train → evaluate pipeline and the
  demo), Ruff, and GitHub Actions CI that runs a CPU smoke training on every push.

## Results

Expected test accuracy with the included configs (single run, 10,000 test images):

| Config | Model | Epochs | Expected test accuracy | Time on a laptop RTX GPU* |
|---|---|---|---|---|
| `configs/simple_cnn.yaml` | Simple CNN | 30 | about 89–91% | about 5 min |
| `configs/resnet18.yaml` | ResNet-18 | 30 | **about 94–95%** | about 10–20 min |
| `configs/resnet18_strong.yaml` | ResNet-18 + AutoAugment + MixUp/CutMix | 100 | about 95.5–96% | about 45–60 min |

\*Rough guide for a recent laptop GPU with mixed precision; your numbers will vary. For context,
the original Cutout paper reports 95.3% for ResNet-18 with Cutout after 200 epochs
([DeVries and Taylor, 2017](https://arxiv.org/abs/1708.04552)), and the PyTorch Lightning
ResNet-18 baseline reaches 93–94% in 40–50 epochs with a one-cycle schedule.

Measured results (filled in by `make report`):

<!-- RESULTS:START -->

_Not measured yet. Run the training and `make report` to fill this in._

<!-- RESULTS:END -->

`make report` also adds the training curves, confusion matrix, per-class accuracy, reliability
diagram and Grad-CAM figures from `docs/figures/` to the block above.

## Quick start

```bash
git clone https://github.com/hima1323/cifar10-classifier.git
cd cifar10-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install PyTorch for your machine first (see https://pytorch.org/get-started/locally/), e.g. CUDA 12.4:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev,demo]"

pytest          # 64 tests, under a minute on CPU
make smoke      # 2-epoch run on random images: checks the whole pipeline without a download
```

## Train on your GPU

```bash
# ResNet-18, 30 epochs. CIFAR-10 (about 170 MB) downloads to data/ on the first run.
python -m cifar10cls.train --config configs/resnet18.yaml

# Baseline CNN, and the longer, stronger recipe
python -m cifar10cls.train --config configs/simple_cnn.yaml
python -m cifar10cls.train --config configs/resnet18_strong.yaml
```

Every config value can be overridden from the command line:

```bash
python -m cifar10cls.train --config configs/resnet18.yaml --epochs 50 --lr 0.15 --mix cutmix --cutout 0
python -m cifar10cls.train --config configs/resnet18.yaml --compile           # PyTorch 2.x, CUDA
python -m cifar10cls.train --config configs/resnet18.yaml --device mps        # Apple Silicon
python -m cifar10cls.train --config configs/resnet18.yaml --resume runs/resnet18/last.pt
```

If memory is tight, lower `--batch-size` to 256 and `--lr` to 0.1. On Windows, use
`--num-workers 0` if data loading hangs.

Each run writes to `runs/<name>/`: `best.pt`, `last.pt`, `history.json`, `summary.json` and
`config.json`.

## Evaluate and explain

```bash
# Metrics, confusion matrix, per-class accuracy, Grad-CAM samples and confident mistakes
python -m cifar10cls.evaluate --checkpoint runs/resnet18/best.pt --out docs/figures --tta
python scripts/update_readme.py docs/figures/metrics.json   # writes the numbers into this README

# Add the corruption benchmark (26 passes over the test set, a few minutes on a GPU)
python -m cifar10cls.evaluate --checkpoint runs/resnet18/best.pt --out docs/figures --robustness

# Grad-CAM for any image (optionally for a chosen class)
python -m cifar10cls.gradcam --checkpoint runs/resnet18/best.pt --image my_cat.jpg --out cam.png
python -m cifar10cls.gradcam --checkpoint runs/resnet18/best.pt --image my_cat.jpg --target dog

# Classify a whole folder: top-3 classes and an "is this even one of the ten?" score, as CSV
python -m cifar10cls.predict --checkpoint runs/resnet18/best.pt photos/ --out predictions.csv
```

`make report` runs the first two commands, and `make report-full` adds flip TTA and the corruption benchmark.

### Calibration and robustness

A 95% accurate model can still be badly over-confident, which matters as soon as anyone acts on
the probabilities. The report measures **expected calibration error** (ECE: bin predictions by
confidence and average the gap between confidence and accuracy) and draws a reliability diagram.
It then fits a single **temperature** T on the even-indexed half of the test set and reports ECE
on the odd-indexed half, so the improvement isn't measured on the data it was tuned on. Dividing
the logits by T never changes a prediction, only how sure the model says it is.

`--robustness` re-runs the test set under five corruptions at five severities. The corruptions are
generated on the fly rather than downloaded, so compare these numbers between your own runs, not
with published CIFAR-10-C tables.

## Demo app

```bash
streamlit run app/app.py
```

Upload a photo (or use the example, or draw a random CIFAR-10 test image if the dataset is
downloaded) to see:

- the predicted class, its confidence and the margin over the runner-up,
- the top-k class probabilities,
- Grad-CAM for the prediction, and side by side for the next most likely classes, which shows
  what evidence the network found for each,
- what the model actually sees at 32 × 32.

The overlay strength, colour map and number of classes are adjustable in the sidebar.

**Deploying the demo** (for example on Streamlit Community Cloud with `app/app.py` as the entry
point): export the trained weights in float16 (about 22 MB) and commit them, and the app picks them
up from `weights/`:

```bash
python -m cifar10cls.evaluate --checkpoint runs/resnet18/best.pt --out docs/figures
python scripts/export_weights.py runs/resnet18/best.pt weights/resnet18_cifar10.pt \
    --metrics docs/figures/metrics.json
git add weights/resnet18_cifar10.pt && git commit -m "Add trained weights" && git push
```

`--metrics` stores the measured test accuracy and the calibration temperature, so the demo shows
calibrated probabilities. When the probability is spread over many classes, the demo warns that the
photo may not be one of the ten.

Without weights the app shows how to train them and accepts an uploaded checkpoint.

**ONNX export** for use outside PyTorch (ONNX Runtime, OpenCV DNN, TensorRT, the browser):

```bash
pip install -e ".[onnx]"
python scripts/export_onnx.py weights/resnet18_cifar10.pt weights/resnet18_cifar10.onnx
```

The script checks that ONNX Runtime gives the same logits as PyTorch and times both on the CPU.
The graph takes a normalised `(N, 3, 32, 32)` float32 batch and returns logits.

## How Grad-CAM works here

For a class score *yᶜ* and the feature maps *Aₖ* of ResNet-18's last residual block (512 maps of
4 × 4), Grad-CAM ([Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)) computes

- channel weights αₖ = mean over (i, j) of ∂yᶜ / ∂Aₖ[i, j],
- the map L = ReLU(Σₖ αₖ Aₖ), upsampled to the input size and scaled to [0, 1].

`cifar10cls/gradcam.py` does this with a forward hook and a tensor gradient hook, restores the
model's train/eval mode and removes its hooks when used as a context manager. A unit test builds a
model with a known receptive field and checks that the heatmap peaks where the evidence is.

## Project layout

```
cifar10-classifier/
├── app/app.py                 Streamlit demo
├── configs/                   YAML training configs (resnet18, resnet18_strong, simple_cnn, smoke)
├── docs/figures/              Report figures written by evaluate.py
├── scripts/                   export_weights.py, export_onnx.py, update_readme.py, make_diagram.py
├── src/cifar10cls/
│   ├── models.py              SimpleCNN, ResNet-18/34 (CIFAR variants)
│   ├── data.py                Datasets, transforms, Cutout
│   ├── mixing.py              MixUp and CutMix
│   ├── train.py               Training loop: one-cycle, AMP, checkpoints, resume
│   ├── evaluate.py            Metrics and the report
│   ├── calibration.py         ECE, reliability bins, temperature scaling
│   ├── robustness.py          On-the-fly corruption benchmark
│   ├── gradcam.py             Grad-CAM and overlays
│   ├── predict.py             Batch prediction to CSV
│   └── plots.py               Figures
└── tests/                     pytest suite
```

## References

- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016.
- R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017.
- T. DeVries, G. W. Taylor. *Improved Regularization of Convolutional Neural Networks with Cutout*. 2017.
- H. Zhang et al. *mixup: Beyond Empirical Risk Minimization*. ICLR 2018.
- S. Yun et al. *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*. ICCV 2019.
- L. N. Smith, N. Topin. *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates*. 2017.
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks*. ICML 2017.
- D. Hendrycks, T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*. ICLR 2019.
- A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*. 2009 (the CIFAR-10 dataset).

The example photo in `app/assets/` is "Chelsea the cat" by Stefan van der Walt (CC0), from the
scikit-image sample data.

## Model card

[MODEL_CARD.md](MODEL_CARD.md) covers intended use, data, evaluation and known failure modes.

## Licence

MIT. See [LICENSE](LICENSE).
