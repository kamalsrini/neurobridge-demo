# 🧠 NeuroBridge Signal Processing Demo

Interactive demonstration of the NeuroBridge brain-to-feature extraction pipeline for bypassing spinal cord injuries.

## Overview

NeuroBridge creates a digital pathway that bypasses injured areas of the spinal cord by:
1. **Recording** brain signals from the motor cortex
2. **Filtering** and cleaning the signals
3. **Extracting** movement intentions using ICA
4. **Estimating** smooth kinematics with Kalman filtering
5. **Stimulating** muscles via FES to produce movement

## Pipeline Stages

### Stage 1: Neural Signal Recording
Simulates multi-channel electrode recordings from the motor cortex, including:
- Motor intention signals
- Eye blink artifacts
- Muscle artifacts
- 60Hz power line noise
- Background neural activity

### Stage 2: Anti-Aliasing Filter
- Butterworth low-pass filter removes frequencies above the Nyquist limit
- 60Hz notch filter removes power line interference
- Prevents aliasing artifacts during digitization

### Stage 3: Analog-to-Digital Conversion (ADC)
- Converts continuous analog signals to discrete digital values
- Configurable bit depth (8-24 bits)
- Shows quantization error visualization

### Stage 4: Independent Component Analysis (ICA)
- Separates mixed electrode signals into independent sources
- Automatically classifies components (motor, artifacts, noise)
- Extracts clean motor intention signals

### Stage 5: Kalman Filter
- Estimates smooth movement kinematics (position, velocity, acceleration)
- Provides uncertainty estimates
- Optimal for real-time control applications

### Stage 6: FES Output
- Converts movement commands to stimulation parameters
- Outputs pulse amplitude, width, and frequency
- Ready for functional electrical stimulation

## Installation

```bash
# Navigate to the demo directory
cd neurobridge-demo

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Running the Demo

```bash
# Start the Streamlit app
streamlit run app.py
```

The demo will open in your browser at `http://localhost:8501`

## Interactive Controls

The sidebar provides controls for all pipeline parameters:

- **Signal Generation**: Duration, channels, sampling rate
- **Anti-Aliasing Filter**: Cutoff frequency, filter order
- **ADC**: Bit depth (resolution)
- **ICA**: Number of components to extract
- **Kalman Filter**: Process and measurement noise

Click "Generate New Signals" to create new random neural data.

## Project Structure

```
neurobridge-demo/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── modules/
    ├── __init__.py
    ├── signal_generator.py   # Neural signal simulation
    ├── filters.py            # Anti-aliasing & ADC
    ├── ica_processor.py      # ICA decomposition
    └── kalman_filter.py      # Kalman filtering & FES
```

## Technical Details

### Signal Generation
- Simulates motor cortex activity with beta (13-30 Hz) and gamma (30-100 Hz) band modulation
- Realistic artifacts: eye blinks, muscle EMG, power line noise
- Volume conduction simulation via mixing matrix

### ICA Implementation
- Uses FastICA (scikit-learn) with unit-variance whitening
- Automatic component classification based on:
  - Kurtosis (eye blinks have high kurtosis)
  - Frequency content (motor in beta/gamma, muscle in high frequencies)
  - Temporal variance patterns

### Kalman Filter
- Constant acceleration state-space model
- State vector: [position, velocity, acceleration]
- Configurable process and measurement noise

## Requirements

- Python 3.9+
- streamlit >= 1.28.0
- numpy >= 1.24.0
- scipy >= 1.11.0
- scikit-learn >= 1.3.0
- plotly >= 5.18.0
- pandas >= 2.0.0

## License

MIT License - Created for Explorer Vision Demo 2026

