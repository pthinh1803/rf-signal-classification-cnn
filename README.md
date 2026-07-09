# RF/Radar Signal Classification Using a Lightweight CNN

## Overview

This project documents and implements a deep-learning pipeline for automatic
RF/radar signal classification. The original project report studies how raw
wireless and radar signals can be represented as time-frequency spectrogram
images, then classified with a compact convolutional neural network.

The repository implements **TFDACA-Lite Net (RaCoM Advanced)**, a lightweight
CNN designed for 12-class RF signal recognition. The model combines inverted
residual blocks, depthwise separable convolutions, time-frequency dual-axis
attention, and the adaptive ACONC activation function. The design target is to
keep the network below 100,000 learnable parameters while maintaining strong
validation performance.

> Scope: the public code trains from prepared RGB spectrogram images. Raw IQ or
> time-domain signal capture, STFT generation scripts, the original dataset, and
> trained checkpoints are not included.

## Objectives

- Classify RF/radar signal spectrograms into 12 known classes.
- Use a compact CNN suitable for future resource-constrained deployment.
- Compare an adaptive ACONC activation model against a ReLU baseline.
- Preserve reproducible training settings such as fixed seed, deterministic
  PyTorch behavior, and documented hyperparameters.
- Evaluate overall accuracy, precision, recall, F1-score, and class confusion.
- Keep public materials free from private dataset files and checkpoint artifacts.

## Background

Traditional RF signal classification often depends on manually designed
features such as spectral energy, variance, entropy, or transform-domain
statistics. Those approaches can work well in controlled settings, but they
require domain expertise and can become brittle when signal conditions,
modulation families, or noise environments change.

This project follows a spectrogram-based deep-learning approach:

1. Represent RF/radar signals in a time-frequency domain.
2. Treat each spectrogram as an RGB image.
3. Train a CNN to learn discriminative local and global spectral patterns.
4. Use lightweight architectural blocks so the model remains small.

The hardest classes in the reference experiment are spectrally similar digital
modulation signals such as `16-QAM`, `BPSK`, `QPSK`, and `PAM4`.

## System Workflow

```text
Raw RF / IQ signal
        |
        v
Preprocessing and windowing
        |
        v
STFT spectrogram generation
        |
        v
RGB spectrogram image dataset
        |
        v
Train / validation transforms
        |
        v
TFDACA-Lite CNN training
        |
        v
Signal class and confidence score
```

<p align="center">
  <img src="images/data-processing-pipeline.png" alt="RF spectrogram data-processing pipeline" width="540">
</p>

## Dataset

The reference report describes a dataset of **76,800 RGB spectrogram images**
covering 12 RF/radar signal categories. Each image is resized to `224 x 224`
and represented as a `3 x 224 x 224` PyTorch tensor.

| Signal group | Classes |
|---|---|
| Digital modulation | 16-QAM, BPSK, QPSK, PAM4 |
| Analog modulation | DSB-AM, B-FM |
| Continuous-phase FSK | CPFSK, GFSK |
| Radar signals | LFM, StepFM, Barker, Rect |

Expected public data layout:

```text
dataset/
|-- train/
|   |-- 16-QAM/
|   |-- B-FM/
|   |-- BPSK/
|   `-- ...
`-- val/
    |-- 16-QAM/
    |-- B-FM/
    |-- BPSK/
    `-- ...
```

See [docs/dataset.md](docs/dataset.md) for a detailed dataset contract,
augmentation notes, and caveats about the unavailable original dataset.

## Data Processing

Training images are resized, converted to tensors, augmented, and normalized.
Validation images use only deterministic resize, tensor conversion, and
normalization.

Training-time augmentation:

- Controlled horizontal time shift.
- Random erasing to simulate local interference or missing spectral content.
- Channel normalization with mean `0.5` and standard deviation `0.5`.
- Optional weighted sampling for class-balance experiments.

<p align="center">
  <img src="images/augmentation-examples.png" alt="Spectrogram augmentation examples from the project report" width="760">
</p>

## Model Architecture

TFDACA-Lite Net is a compact CNN based on the RaCoM Advanced design. It uses a
stem convolution, four inverted residual attention stages, a feature-fusion
layer, global average pooling, dropout, and a 12-class linear classifier.

<p align="center">
  <img src="images/model.png" alt="TFDACA-Lite Net architecture" width="780">
</p>

Core components:

- **Inverted residual blocks:** expand, filter, and project features while
  keeping the model compact.
- **Depthwise separable convolutions:** reduce computation compared with
  standard convolution.
- **TFDACA-Lite attention:** models important time-frequency regions through
  separate time and frequency context branches.
- **ACONC activation:** learns channel-wise activation behavior through
  trainable `p1`, `p2`, and `beta` parameters.
- **Global average pooling:** avoids a large dense feature head.

| Variant | Activation | Learnable parameters |
|---|---:|---:|
| Baseline | ReLU | 94,716 |
| Proposed | ACONC | 98,460 |

See [docs/architecture.md](docs/architecture.md) for the block-level
architecture and design rationale.

## Training Configuration

The reference experiment uses the following setup:

| Setting | Value |
|---|---:|
| Input size | 224 x 224 |
| Batch size | 32 |
| Epochs | 60 |
| Optimizer | AdamW |
| Initial learning rate | 1e-3 |
| Minimum learning rate | 1e-5 |
| Weight decay | 1e-4 |
| Label smoothing | 0.1 |
| Dropout | 0.4 |
| Seed | 42 |

The public implementation exposes these settings through the training CLI so
new runs can be reproduced with a prepared dataset.

## Reference Results

The project report records the following reference result for the ACONC model.
These numbers are included as a public technical reference and have not been
reproduced in this repository because the original dataset and checkpoint are
not included.

| Metric | Reference value |
|---|---:|
| Validation accuracy | 90.48% |
| Macro precision | 90.70% |
| Macro recall | 90.45% |
| Macro F1-score | 90.44% |
| Weighted F1-score | 90.46% |
| Validation samples | 15,360 |

<p align="center">
  <img src="images/training-loss.png" alt="Training and validation loss" width="48%">
  <img src="images/training-accuracy.png" alt="Training and validation accuracy" width="48%">
</p>

The loss curve shows rapid early convergence, while the accuracy curve shows
validation accuracy stabilizing around 90% as training accuracy continues to
increase. This indicates mild overfitting in later epochs.

<p align="center">
  <img src="images/confusion-matrix.png" alt="Confusion matrix for the reference model" width="780">
</p>

Classes such as `LFM`, `Barker`, `B-FM`, `GFSK`, `CPFSK`, and `DSB-AM` are
classified reliably. Most remaining errors occur between spectrally similar
digital modulation classes.

See [results/README.md](results/README.md) for detailed metrics and class-level
analysis.

## Quick Start

### 1. Install Dependencies

```powershell
cd source
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Train the ACONC Model

```powershell
python -m rf_signal_classification.train `
  --data-dir C:\path\to\dataset `
  --output-dir ..\results\runs\aconc `
  --activation aconc
```

### 3. Train the ReLU Baseline

```powershell
python -m rf_signal_classification.train `
  --data-dir C:\path\to\dataset `
  --output-dir ..\results\runs\relu `
  --activation relu
```

### 4. Evaluate a Checkpoint

```powershell
python -m rf_signal_classification.evaluate `
  --data-dir C:\path\to\dataset `
  --checkpoint ..\results\runs\aconc\best.pt `
  --output-dir ..\results\runs\aconc\evaluation
```

### 5. Predict One Spectrogram

```powershell
python -m rf_signal_classification.predict `
  --image C:\path\to\spectrogram.png `
  --checkpoint ..\results\runs\aconc\best.pt
```

## Repository Structure

```text
rf-signal-classification-cnn/
|-- docs/       # Dataset and architecture documentation
|-- images/     # Public diagrams, augmentation examples, and result figures
|-- report/     # Detailed public project summary
|-- results/    # Reference metrics and generated run outputs
|-- source/     # PyTorch model, training, evaluation, and tests
`-- README.md
```

## Limitations

- The original dataset is not included.
- Raw IQ/time-domain to spectrogram conversion is documented conceptually but
  not implemented in this public repository.
- Reference metrics are copied from the project report and are not a new
  reproduced run.
- Digital modulation classes remain the main source of confusion.
- Edge-device latency, memory, and power usage have not been benchmarked.

## Future Improvements

- Add a reproducible raw-signal-to-spectrogram conversion script.
- Publish a small synthetic or open dataset sample for smoke testing.
- Add Grad-CAM or attention visualization for model explainability.
- Improve digital modulation separation with stronger augmentation or hybrid
  CNN-Transformer designs.
- Benchmark inference latency and memory footprint on edge hardware.
- Add model export options such as TorchScript or ONNX.

## Author

**Truong Phuc Thinh**

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE) for
details.
