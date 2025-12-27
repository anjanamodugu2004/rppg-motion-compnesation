# rPPG Motion Compensation

A comprehensive framework for remote photoplethysmography (rPPG) with motion compensation techniques.

## Overview

This project implements various rPPG methods with a focus on motion compensation to improve heart rate estimation accuracy in challenging scenarios with subject movement. The framework includes:

- Face detection and tracking
- Multiple ROI selection strategies
- Motion quantification and compensation
- Adaptive signal processing
- Comprehensive evaluation metrics

## Project Structure

```
rppg-motion-compensation/
├── config/
│   ├── dataset_config.yaml       # Dataset paths and parameters
│   └── algorithm_config.yaml     # Algorithm parameters
├── data/
│   ├── ubfc_rppg/                # UBFC-rPPG dataset location
│   └── processed/                # Processed data storage
├── src/
│   ├── preprocessing/
│   │   ├── face_detection.py     # Face detection algorithms
│   │   ├── roi_extraction.py     # ROI definition and extraction
│   │   ├── skin_segmentation.py  # Skin pixel isolation
│   │   └── motion_quantification.py  # Motion metrics calculation
│   ├── tracking/
│   │   ├── klt_tracker.py        # KLT tracking implementation
│   │   ├── deep_tracker.py       # Deep learning-based tracking
│   │   └── adaptive_roi.py       # Adaptive ROI selection
│   ├── signal_processing/
│   │   ├── color_transforms.py   # RGB to rPPG transformations
│   │   ├── filtering.py          # Bandpass and adaptive filtering
│   │   ├── bss.py                # Blind source separation methods
│   │   └── wavelet_denoising.py  # Wavelet-based denoising
│   ├── evaluation/
│   │   ├── metrics.py            # Performance metrics calculation
│   │   ├── visualization.py      # Result visualization tools
│   │   └── statistical_analysis.py  # Statistical significance tests
│   └── methods/
│       ├── baseline_methods.py   # Traditional rPPG methods
│       ├── adaptive_filtering.py # Adaptive filtering implementation
│       └── motion_compensation.py # Combined motion compensation
├── utils/
│   ├── data_loader.py            # Dataset loading utilities
│   ├── video_utils.py            # Video processing utilities
│   └── signal_utils.py           # Signal processing utilities
└── main.py                       # Main execution script
```

## Features

### Motion Compensation Techniques

1. **Adaptive ROI Selection**
   - Multiple ROI tracking based on facial landmarks
   - Stability-based ROI weighting
   - Fallback mechanisms for tracking failures

2. **Motion-Aware Signal Processing**
   - Dynamic bandpass filtering based on motion magnitude
   - Adaptive wavelet denoising
   - Motion reference signal for adaptive filtering

3. **Signal Fusion**
   - Weighted signal averaging from multiple ROIs
   - Stability-based signal selection

### Implemented rPPG Methods

- **Green**: Simple green channel averaging
- **CHROM**: Chrominance-based method
- **POS**: Plane-Orthogonal-to-Skin method
- **PBV**: Blood volume pulse signature method
- **ICA**: Independent Component Analysis method
- **Motion-Compensated**: Our proposed approach combining multiple techniques

## Installation

### Requirements

- Python 3.7+
- OpenCV
- NumPy
- SciPy
- Matplotlib
- PyWavelets
- scikit-learn
- MediaPipe (for face detection)

### Setup

```bash
# Clone the repository
git https://github.com/geekdyout/rppg-motion-compensation
cd rppg-motion-compensation

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Process a Single Video

```bash
python main.py --mode process --input path/to/video.mp4 --output results --method motion_compensated --visualize
```

### Compare Different Methods

```bash
python main.py --mode compare --input path/to/video.mp4 --output comparison_results --visualize
```

### Process a Dataset

```bash
python main.py --mode dataset --input ubfc_rppg --output dataset_results --method motion_compensated --num_subjects 10
```

## Configuration

You can customize the behavior of the algorithms by modifying the configuration files:

- `config/algorithm_config.yaml`: Parameters for tracking, signal processing, and motion compensation
- `config/dataset_config.yaml`: Dataset paths and parameters

## Evaluation

The framework provides comprehensive evaluation metrics:

- Heart rate estimation error (BPM)
- Pearson correlation coefficient
- Signal-to-noise ratio (SNR)
- Root mean square error (RMSE)
- Mean absolute error (MAE)

Visualization tools include:

- Signal plots
- Frequency spectrum analysis
- Heart rate comparison charts
- Bland-Altman plots
- Motion impact analysis


## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- UBFC-rPPG dataset for providing reference data
