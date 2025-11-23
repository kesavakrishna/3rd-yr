# Complete Technical Documentation

## Project: SCG-to-ECG Signal Conversion Using CycleGAN

This document provides detailed technical documentation of all components in the repository for converting Seismocardiogram (SCG) signals to Electrocardiogram (ECG) signals using deep learning.

---

## Table of Contents

1. [Overview](#overview)
2. [File Descriptions](#file-descriptions)
3. [Data Processing Module](#data-processing-module)
4. [Model Architecture](#model-architecture)
5. [Training Pipeline](#training-pipeline)
6. [Evaluation Metrics](#evaluation-metrics)
7. [Signal Processing Algorithms](#signal-processing-algorithms)
8. [API Reference](#api-reference)

---

## Overview

### Problem Statement
Convert non-invasive SCG signals (captured via accelerometers on the chest) to ECG signals, enabling cardiac monitoring without traditional electrodes.

### Approach
- **Architecture:** CycleGAN with bidirectional generators (SCG→ECG and ECG→SCG)
- **Enhancement:** Transformer-based attention mechanisms for improved signal translation
- **Data:** EDF files from the Basal dataset containing synchronized SCG and ECG recordings

---

## File Descriptions

### `4x2_model.ipynb`
**Purpose:** Main experimental notebook with enhanced 4x2 discriminator architecture

| Section | Description |
|---------|-------------|
| Cells 1-10 | Environment setup, dependency installation, Google Drive mounting |
| Cells 11-16 | Data utilities, signal processing functions, Pan-Tompkins algorithm |
| Cells 17-19 | Model architecture (CycleGAN, TransformerBlock, AttentionDecoder) |
| Cells 20-60 | Training execution and monitoring |
| Cells 61-128 | Evaluation, visualization, and metrics computation |

**Key Features:**
- 4 discriminators (d_A1, d_A2, d_B1, d_B2) for improved adversarial training
- Huber loss for robustness to outliers
- BatchNormalization + InstanceNormalization combination

### `b_to_b_SCG_to_ECG_signal_1_without_bandpass_filter_DEC21.ipynb`
**Purpose:** Beat-to-beat signal conversion without bandpass filtering

| Section | Description |
|---------|-------------|
| Cells 1-8 | Setup and file configuration |
| Cells 9-12 | DataUtils and TrainUtils classes |
| Cells 13-14 | CycleGAN and TransformerBlock implementation |
| Cells 15+ | Training and evaluation |

**Key Features:**
- Raw signal processing (no bandpass filter)
- 2 discriminators (simpler architecture)
- Focus on beat-level conversion accuracy

### `3-2Project/finalCode/b_to_b_SCG_to_ECG_signal_1_without_bandpass_filter_DEC21_(1).ipynb`
**Purpose:** Production-ready finalized code for the project

---

## Data Processing Module

### Class: `DataUtils`

Handles all data loading, preprocessing, and signal manipulation operations.

#### Constructor
```python
def __init__(self) -> None
```
Initializes with the global `fileNames` list containing EDF file names.

#### Methods

##### `readData(sigNum, path)`
Reads physiological signals from EDF files.

```python
def readData(self, sigNum, path="/content/drive/MyDrive/drive-download-20230428T081947Z-001/")
```

**Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `sigNum` | int | Index into `fileNames` list |
| `path` | str | Directory containing EDF files |

**Returns:**
- `scg`: numpy array of shape (1, n_samples) - SCG signal from channel 3
- `abdECG`: numpy array of shape (1, n_samples) - ECG signal from channel 0
- `fs`: list containing sampling frequency (in 4x2_model.ipynb variant)

**Processing Steps:**
1. Open EDF file using `pyedflib.EdfReader`
2. Read ECG from channel 0, SCG from channel 3
3. Apply z-score normalization using `sklearn.preprocessing.scale`
4. Downsample by factor of 5 (1000 Hz → 200 Hz) using `scipy.signal.resample`

**Example:**
```python
dataUtils = DataUtils()
scg, ecg = dataUtils.readData(0, "/path/to/data/")
# scg.shape = (1, num_samples)
# ecg.shape = (1, num_samples)
```

---

##### `windowingSig(sig1, sig2, windowSize)`
Segments continuous signals into fixed-size windows for batch processing.

```python
def windowingSig(self, sig1, sig2, windowSize=15)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sig1` | ndarray | - | First signal (SCG) of shape (1, total_samples) |
| `sig2` | ndarray | - | Second signal (ECG) of shape (1, total_samples) |
| `windowSize` | int | 15 | Samples per window |

**Returns:**
- `signalsWindow1`: List of windows from sig1, each of shape (windowSize, 1)
- `signalsWindow2`: List of windows from sig2, each of shape (windowSize, 1)

**Implementation:**
```python
signalsWindow1 = [sig1[:, i:i+windowSize].transpose()
                  for i in range(0, signalLen - windowSize, windowSize)]
```

---

##### `adaptFilterOnSig(src, ref)`
Applies Normalized Least Mean Squares (NLMS) adaptive filtering.

```python
def adaptFilterOnSig(self, src, ref)
```

**Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | list | Source signal windows |
| `ref` | list | Reference signal windows |

**Returns:** Filtered reference signals

**Algorithm:** Uses `padasip.filters.FilterNLMS` with:
- Filter order: n=4
- Step size: mu=0.1
- Weight initialization: random

---

##### `calculateICA(sdSig, component)`
Performs Independent Component Analysis for signal separation.

```python
def calculateICA(self, sdSig, component=7)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sdSig` | ndarray | - | Input signal windows |
| `component` | int | 7 | Number of ICA components |

**Returns:** Array of ICA-transformed signals

**Uses:** `sklearn.decomposition.FastICA` with max_iter=1000

---

##### `createDelayRepetition(signal, numberDelay, delay)`
Creates time-delayed copies of signals for multi-channel input.

```python
def createDelayRepetition(self, signal, numberDelay=4, delay=10)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `signal` | ndarray | - | Input signal |
| `numberDelay` | int | 4 | Number of delayed copies |
| `delay` | int | 10 | Delay in samples between copies |

**Returns:** Signal array with delayed repetitions

**Implementation:**
```python
signal = np.repeat(signal, numberDelay, axis=0)
for row in range(1, signal.shape[0]):
    signal[row, :] = np.roll(signal[row, :], shift=delay * row)
```

---

##### `butter_bandpass_filter(data, lowcut, highcut, fs, order, axis)`
Applies Butterworth bandpass filter.

```python
def butter_bandpass_filter(self, data, lowcut, highcut, fs, order=3, axis=1)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | ndarray | - | Input signal |
| `lowcut` | float | - | Low cutoff frequency (Hz) |
| `highcut` | float | - | High cutoff frequency (Hz) |
| `fs` | float | - | Sampling frequency (Hz) |
| `order` | int | 3 | Filter order |
| `axis` | int | 1 | Axis along which to filter |

**Returns:** Filtered signal

**Uses:** `scipy.signal.butter` and `scipy.signal.filtfilt` for zero-phase filtering

---

## Model Architecture

### Class: `TransformerBlock`

Custom Keras layer implementing multi-head self-attention.

```python
class TransformerBlock(Layer):
    def __init__(self, embed_dim, num_heads, rate=0.1)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embed_dim` | int | - | Embedding dimension (sequence length) |
| `num_heads` | int | - | Number of attention heads |
| `rate` | float | 0.1 | Dropout rate |

**Components:**
- `MultiHeadAttention`: Self-attention mechanism
- `LayerNormalization`: Normalization with epsilon=1e-4
- `Dropout`: Regularization

**Forward Pass:**
```python
def call(self, inputs):
    attn_output = self.att(inputs, inputs)  # Self-attention
    attn_output = self.dropout1(attn_output)
    out1 = self.layernorm1(inputs * attn_output)  # Multiplicative attention
    return out1
```

---

### Class: `CycleGAN`

Main model class implementing bidirectional signal translation.

#### Constructor
```python
def __init__(self, row, col)
```

**Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `row` | int | Signal window length (samples) |
| `col` | int | Number of channels |

**Initialized Components:**

| Component | Type | Description |
|-----------|------|-------------|
| `g_AB` | Model | Generator: Domain A (SCG) → Domain B (ECG) |
| `g_BA` | Model | Generator: Domain B (ECG) → Domain A (SCG) |
| `d_A` / `d_A1`, `d_A2` | Model | Discriminator(s) for Domain A |
| `d_B` / `d_B1`, `d_B2` | Model | Discriminator(s) for Domain B |
| `combined` | Model | End-to-end training model |

**Hyperparameters:**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `gf` | 6 | Generator first layer filters |
| `df` | 13 | Discriminator first layer filters |
| `lambda_cycle` | 4.0 | Cycle consistency loss weight |
| `lambda_id` | 0.04 | Identity loss weight |

---

#### Method: `build_generator(img_shape)`

Constructs the U-Net style generator with attention.

**Architecture:**
```
Input (window_size, channels)
    ↓
Conv1D (30 filters, kernel=60, LeakyReLU)
    ↓
InstanceNormalization + BatchNormalization
    ↓
TransformerBlock (self-attention)
    ↓
Normalization
    ↓
Lambda (multiplicative attention masking)
    ↓
Conv1D (17 filters, kernel=240)
    ↓
Conv1D (13 filters, kernel=240)
    ↓
Conv1D (13 filters, kernel=240)
    ↓
Conv1D (1 filter, kernel=1)
    ↓
Output (window_size, 1)
```

**Key Functions:**

```python
def conv1DWithSINE(layer_input, filters, f_size=60):
    d = Conv1D(filters, kernel_size=f_size, padding='same', activation='LeakyReLU')(layer_input)
    d = InstanceNormalization()(d)
    d = BatchNormalization()(d)
    return d

def multiply(x):
    mask, image = x
    return image * K.clip(mask, 0.8, 1)  # Attention masking
```

---

#### Method: `build_discriminator(img_shape)`

Constructs the PatchGAN-style discriminator.

**Architecture:**
```
Input (window_size, channels)
    ↓
Conv1D (13 filters, kernel=33, LeakyReLU)
    ↓
InstanceNormalization + BatchNormalization
    ↓
Conv1D (13 filters) × 5 layers
    ↓
Conv1D (1 filter)
    ↓
Output (window_size, 1)  # Per-sample validity
```

---

#### Method: `train(x_train, y_train, epochs, batch_size, sample_interval)`

Main training loop implementing CycleGAN training.

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `x_train` | ndarray | - | Domain A training data (SCG) |
| `y_train` | ndarray | - | Domain B training data (ECG) |
| `epochs` | int | - | Number of training epochs |
| `batch_size` | int | 1 | Batch size |
| `sample_interval` | int | 5 | Interval for saving samples |

**Training Steps per Batch:**
1. Generate fake samples: `fake_B = g_AB(imgs_A)`, `fake_A = g_BA(imgs_B)`
2. Generate reconstructions: `reconstr_A = g_BA(fake_B)`, `reconstr_B = g_AB(fake_A)`
3. Train discriminators on real and fake samples
4. Train generators via combined model

**Losses:**
- Adversarial loss: Huber loss
- Cycle consistency loss: `lambda_cycle * ||g_BA(g_AB(A)) - A||`
- Identity loss: `lambda_id * ||g_BA(A) - A||`

**Model Saving:**
```python
self.g_AB.save("ECG2FECG.h5", overwrite=True)  # SCG→ECG generator
self.g_BA.save("FECG2ECG.h5", overwrite=True)  # ECG→SCG generator
```

---

#### Method: `sample_images(epoch, batch_idx, imgs_A, imgs_B)`

Generates and saves visualization of translations.

**Output:** 2×3 grid showing:
- Row 1: Original A, Translated A→B, Reconstructed A
- Row 2: Original B, Translated B→A, Reconstructed B

---

### Class: `AttentionDecoder`

Bahdanau-style attention decoder for sequence-to-sequence tasks.

```python
class AttentionDecoder:
    def __init__(self, units, output_dim, activation='tanh', ...)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `units` | int | - | Hidden state dimension |
| `output_dim` | int | - | Output vocabulary/label size |
| `activation` | str | 'tanh' | Activation function |
| `return_probabilities` | bool | False | Return attention weights |

**Reference:** Bahdanau et al., "Neural machine translation by jointly learning to align and translate" (arXiv:1409.0473)

---

## Training Pipeline

### Class: `TrainUtils`

Manages data preparation and train/test splitting.

#### Method: `prepareData(delay, path)`

Loads and preprocesses all data files.

```python
def prepareData(self, delay=5, path="/content/drive/MyDrive/.../")
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `delay` | int | 5 | Sample delay for repetition |
| `path` | str | - | Data directory path |

**Processing Pipeline:**
1. Read first file and create delay repetitions
2. Loop through remaining files, append data
3. Apply windowing to create training samples

**Returns:**
- `scgWindows`: Windowed SCG data
- `ecgWindows`: Windowed ECG data

---

#### Method: `trainTestSplit(sig, label, trainPercent, shuffle)`

Splits data into training and test sets.

```python
def trainTestSplit(self, sig, label, trainPercent, shuffle=True)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sig` | list | - | Input signals |
| `label` | list | - | Target signals |
| `trainPercent` | float | - | Training data fraction (e.g., 0.75) |
| `shuffle` | bool | True | Shuffle before splitting |

**Returns:** `X_train, X_test, y_train, y_test` as numpy arrays

---

### Class: `TestCycleGAN`

Unit test class for validating training pipeline.

```python
class TestCycleGAN(TestCase):
    def test_trainSignal(self, path="..."):
        # Prepare data
        scgWindows, ecgWindows = self.trainUtils.prepareData(delay=2, path=path)
        # Split data
        X_train, X_test, Y_train, y_test = self.trainUtils.trainTestSplit(
            scgWindows, ecgWindows, 0.75)
        # Reshape for model input
        X_train = np.reshape(X_train, [-1, X_train.shape[1], X_train.shape[2]])
```

---

## Evaluation Metrics

### Regression Metrics

#### Mean Squared Error (MSE)
```python
from sklearn.metrics import mean_squared_error
mse = mean_squared_error(y_test.flatten(), x_g_AB.flatten())
```
**Interpretation:** Lower is better. Measures average squared difference.

#### R² Score (Coefficient of Determination)
```python
from sklearn.metrics import r2_score
r2 = r2_score(y_test_new, y_pred)
```
**Interpretation:** Range [-∞, 1]. Higher is better. 1.0 indicates perfect prediction.

#### Pearson Correlation
```python
from scipy.stats import pearsonr
corr, pval = pearsonr(true.flatten(), pre.flatten())
```
**Interpretation:** Range [-1, 1]. Higher absolute value indicates stronger linear relationship.

### Peak Detection Metrics

#### F1 Score, Accuracy, Precision, Recall
```python
from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score
```
Used for evaluating QRS peak detection accuracy.

---

## Signal Processing Algorithms

### Pan-Tompkins QRS Detection

Implementation for detecting R-peaks in ECG signals.

```python
def codeFn(ecg, fs):
    """
    Pan-Tompkins algorithm for QRS complex detection.

    Parameters:
        ecg: 1D array of ECG signal
        fs: Sampling frequency in Hz

    Returns:
        qrs_idx: Array of R-peak indices
    """
    nyquist = 0.5 * fs

    # Step 1: Bandpass filter (5-15 Hz)
    low_cutoff = 5
    high_cutoff = 15
    b, a = butter(1, [low_cutoff/nyquist, high_cutoff/nyquist], btype='band')
    ecg_filt = filtfilt(b, a, ecg)

    # Step 2: Differentiation
    b = np.array([1, 0, -1])
    ecg_diff = np.convolve(ecg_filt, b, mode='same')

    # Step 3: Squaring
    ecg_sq = ecg_diff ** 2

    # Step 4: Moving window integration
    ma_len = int(0.08 * fs)  # 80ms window
    ecg_ma = np.convolve(ecg_sq, np.ones(ma_len)/ma_len, mode='same')

    # Step 5: Peak detection
    qrs_idx, _ = find_peaks(
        ecg_ma,
        distance=int(0.2 * fs),  # Minimum 200ms between peaks
        height=0.2 * np.max(ecg_ma)  # Threshold at 20% of max
    )

    return qrs_idx
```

**Algorithm Steps:**
1. **Bandpass Filter:** Attenuates noise outside 5-15 Hz band
2. **Differentiation:** Emphasizes QRS slopes
3. **Squaring:** Makes all values positive, amplifies large differences
4. **Moving Average:** Smooths signal, produces single peak per QRS
5. **Peak Detection:** Finds local maxima with constraints

---

## API Reference

### Quick Reference Table

| Class | Method | Purpose |
|-------|--------|---------|
| `DataUtils` | `readData()` | Load EDF file |
| `DataUtils` | `windowingSig()` | Segment signals |
| `DataUtils` | `butter_bandpass_filter()` | Filter signals |
| `DataUtils` | `calculateICA()` | ICA decomposition |
| `DataUtils` | `adaptFilterOnSig()` | NLMS filtering |
| `DataUtils` | `createDelayRepetition()` | Time-delay embedding |
| `TrainUtils` | `prepareData()` | Full data pipeline |
| `TrainUtils` | `trainTestSplit()` | Split data |
| `CycleGAN` | `build_generator()` | Create generator model |
| `CycleGAN` | `build_discriminator()` | Create discriminator model |
| `CycleGAN` | `train()` | Train models |
| `CycleGAN` | `sample_images()` | Visualize results |
| `TransformerBlock` | `call()` | Forward pass |
| - | `codeFn()` | Pan-Tompkins QRS detection |
| - | `batch_creation()` | Create mini-batches |

### Typical Usage Flow

```python
# 1. Initialize utilities
dataUtils = DataUtils()
trainUtils = TrainUtils()

# 2. Prepare data
scgWindows, ecgWindows = trainUtils.prepareData(delay=2, path="/path/to/data/")

# 3. Split data
X_train, X_test, y_train, y_test = trainUtils.trainTestSplit(
    scgWindows, ecgWindows, trainPercent=0.75
)

# 4. Reshape for model
X_train = np.reshape(X_train, [-1, X_train.shape[1], X_train.shape[2]])
y_train = np.reshape(y_train, [-1, y_train.shape[1], y_train.shape[2]])

# 5. Initialize and train model
cycleGAN = CycleGAN(row=1000, col=1)
cycleGAN.train(X_train, y_train, epochs=100, batch_size=1)

# 6. Generate predictions
generated_ecg = cycleGAN.g_AB.predict(X_test)

# 7. Evaluate
mse = mean_squared_error(y_test.flatten(), generated_ecg.flatten())
corr, _ = pearsonr(y_test.flatten(), generated_ecg.flatten())
```

---

## Appendix

### Dependencies Installation

```bash
# Core ML frameworks
pip install tensorflow
pip install keras

# Signal processing
pip install pyedflib
pip install padasip
pip install scipy

# ML utilities
pip install scikit-learn

# Visualization
pip install matplotlib

# Keras extensions (for InstanceNormalization)
pip install git+https://www.github.com/keras-team/keras-contrib.git

# Optional
pip install tensorflow-addons
```

### EDF File Structure

| Channel | Signal | Typical Frequency |
|---------|--------|-------------------|
| 0 | ECG | 1000 Hz |
| 1 | (varies) | - |
| 2 | (varies) | - |
| 3 | SCG | 1000 Hz |

### Model Output Files

| File | Content |
|------|---------|
| `ECG2FECG.h5` | Trained SCG→ECG generator |
| `FECG2ECG.h5` | Trained ECG→SCG generator |
| `images/ECG2FECG/*.png` | Training visualizations |
