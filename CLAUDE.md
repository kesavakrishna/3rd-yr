# CLAUDE.md - AI Assistant Guide

## Project Overview

This repository contains research code for **SCG-to-ECG Signal Conversion** using deep learning. The project focuses on converting Seismocardiogram (SCG) signals to Electrocardiogram (ECG) signals using CycleGAN architecture with Transformer-based attention mechanisms.

**Primary Use Case:** Biomedical signal processing research for non-invasive cardiac monitoring.

## Repository Structure

```
3rd-yr/
├── 4x2_model.ipynb                    # Main CycleGAN model with 4x2 architecture
├── b_to_b_SCG_to_ECG_signal_*.ipynb   # Beat-to-beat SCG to ECG conversion experiments
├── 3-2Project/
│   └── finalCode/
│       └── *.ipynb                    # Final production-ready code
└── README.md
```

## Key Components

### 1. Data Processing (`DataUtils` class)
- **File Format:** EDF (European Data Format) files for physiological signals
- **Data Source:** Basal dataset files (`b0XX.edf`)
- **Signal Channels:**
  - Channel 0: ECG signal
  - Channel 3: SCG signal
- **Preprocessing:**
  - Signal scaling using `sklearn.preprocessing.scale`
  - Downsampling from 1000 Hz to 200 Hz
  - Windowing (default: 1000 samples per window)
  - Optional bandpass filtering and ICA decomposition

### 2. Model Architecture (`CycleGAN` class)
- **Framework:** TensorFlow/Keras
- **Architecture:** CycleGAN with:
  - **Generators:** Conv1D + Transformer blocks + LSTM + Attention
  - **Discriminators:** Conv1D with LeakyReLU activation
  - **Normalization:** InstanceNormalization, LayerNormalization, BatchNormalization
- **Attention Mechanisms:**
  - `TransformerBlock`: Multi-head self-attention
  - `AttentionDecoder`: Bahdanau-style attention

### 3. Training Utilities (`TrainUtils` class)
- Data preparation with configurable delay parameters
- Train/test splitting (default: 75/25 split)
- Windowing and signal segmentation

### 4. Evaluation
- **Metrics Used:**
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)
  - R² Score
  - Pearson Correlation
  - F1 Score, Accuracy, Precision, Recall (for peak detection)

## Development Environment

### Platform
- **Primary:** Google Colab
- **GPU:** CUDA-enabled for TensorFlow acceleration
- **Python:** 3.x

### Key Dependencies
```python
tensorflow >= 2.x
keras
keras-contrib          # For InstanceNormalization
pyedflib               # EDF file reading
padasip                # Adaptive filtering
scipy                  # Signal processing
scikit-learn           # ML utilities
matplotlib             # Visualization
numpy
pandas
```

### Installation Commands (in Colab)
```bash
pip install keras-contrib
pip install pyedflib
pip install padasip
pip install tensorflow-addons
```

## Working with the Code

### Data Path Configuration
The notebooks expect data files in Google Drive paths. Update these paths when running:
```python
path = "/content/drive/MyDrive/drive-download-XXXXXXX/"
```

### Running Experiments
1. Mount Google Drive
2. Configure file paths in `DataUtils` and `TrainUtils`
3. Set `fileNames` list for the EDF files to process
4. Execute cells sequentially

### Key Parameters
| Parameter | Description | Default |
|-----------|-------------|---------|
| `delay` | Signal delay for repetition | 5 |
| `windowSize` | Samples per window | 1000 |
| `fs` | Sampling frequency | 1000 Hz → 200 Hz |
| `train_split` | Training data ratio | 0.75 |

## Code Conventions

### Naming
- Classes: PascalCase (`DataUtils`, `TrainUtils`, `CycleGAN`)
- Functions: camelCase (`readData`, `prepareData`, `windowingSig`)
- Variables: snake_case (`scg_windows`, `ecg_all`)

### Signal Variables
- `scg` / `scgAll`: Seismocardiogram signals
- `ecg` / `ecgAll`: Electrocardiogram signals
- `abdECG`: Abdominal ECG
- `fs`: Sampling frequency

### File Naming Convention
- Notebooks follow pattern: `<experiment>_<config>_<date>.ipynb`
- Example: `b_to_b_SCG_to_ECG_signal_1_without_bandpass_filter_DEC21.ipynb`

## Important Notes for AI Assistants

### Do
- Preserve existing signal processing pipelines
- Maintain consistency with TensorFlow/Keras patterns
- Keep data paths configurable
- Document any changes to model architecture
- Test on small data subsets before full training

### Don't
- Modify core signal processing without understanding physiological implications
- Change sampling rates without updating dependent calculations
- Remove commented experimental code (may be needed for ablation studies)
- Alter file reading logic that handles EDF format specifics

### Common Tasks
1. **Adding new model variant:** Create new notebook, copy base architecture, modify as needed
2. **Changing data source:** Update `path` parameter in `TrainUtils.prepareData()`
3. **Adjusting window size:** Modify `windowSize` parameter and ensure model input shapes match
4. **Adding metrics:** Extend evaluation cells at notebook end

## Pan-Tompkins Algorithm
The repository includes implementation of Pan-Tompkins QRS detection algorithm for ECG peak identification:
- Bandpass filtering (5-15 Hz)
- Differentiation and squaring
- Moving window integration
- Peak detection with `scipy.signal.find_peaks`

## Testing
- Use `TestCycleGAN` class for unit testing
- Run `test_trainSignal()` for basic training pipeline validation
- Visual inspection of generated ECG vs. reference ECG is recommended

## Git Workflow
- Main development on `main` branch
- Notebooks created/saved via Google Colab integration
- Commit messages reference Colaboratory updates
