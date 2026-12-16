# Model card: CIFAR-10 ResNet-18

Follows the outline of Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019).

## Model details

- **Architecture**: ResNet-18 adapted for 32 × 32 inputs (3 × 3 stem, no max-pool), 11.2M
  parameters, 0.56 GMACs per image. A VGG-style baseline (1.2M parameters) is also provided.
- **Training**: SGD with Nesterov momentum, one-cycle learning rate, label smoothing 0.1, random
  crop and flip, Cutout 16 (`configs/resnet18.yaml`), 30 epochs, mixed precision on CUDA.
- **Author**: Himanshu Patel. **Licence**: MIT.

## Intended use

- Teaching and demonstrating image classification, data augmentation, calibration and Grad-CAM.
- Classifying small, centred photos of the ten CIFAR-10 classes: airplane, automobile, bird, cat,
  deer, dog, frog, horse, ship, truck.

**Not intended for** any decision that affects people, safety or money. The model only knows ten
classes, so every image, however unrelated, gets one of those ten labels.

## Data

CIFAR-10 (Krizhevsky, 2009): 50,000 training and 10,000 test images at 32 × 32, ten balanced
classes, collected from the web in the late 2000s. The images reflect the photography and objects
of that time and place (for example, mostly older car and lorry models).

## Evaluation

`python -m cifar10cls.evaluate --checkpoint runs/resnet18/best.pt --out docs/figures --tta --robustness`
writes every number below to `docs/figures/metrics.json`.

| Metric | Value |
|---|---|
| Test accuracy | not measured yet (expected about 94–95%) |
| Macro F1 | not measured yet |
| Expected calibration error, before and after temperature scaling | not measured yet |
| Mean accuracy under the five on-the-fly corruptions | not measured yet |

Fill this table in from `metrics.json` after training. Report a single run and say so, or the mean
and spread over several seeds.

## Limitations and known failure modes

- **Resolution**: uploads are shrunk to 32 × 32, so fine detail is lost. Large, cluttered or
  off-centre scenes are often misread.
- **Similar classes**: cat and dog, and automobile and truck, are the usual confusions on CIFAR-10.
- **Out-of-distribution input**: photos outside the ten classes still get a confident-looking
  label. The demo warns when the probabilities are spread out (normalised entropy above 0.6), but
  this is a heuristic, not a detector.
- **Shift**: accuracy drops under noise, blur and low contrast. `--robustness` measures how much.
- **Explanations**: Grad-CAM is computed on a 4 × 4 feature map and then upsampled, so heatmaps are
  coarse. They show where evidence for a class was found, not why the model is right.
