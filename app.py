"""
NeuroBridge Signal Processing Demo
Interactive Streamlit application demonstrating the brain-to-feature extraction pipeline.

This demo visualizes how NeuroBridge processes neural signals:
1. Raw brain signals from motor cortex electrodes
2. Anti-aliasing filter removes high-frequency noise
3. ADC converts analog to digital
4. ICA separates mixed signals into independent components
5. Kalman filter estimates smooth movement kinematics
6. Final features for FES (Functional Electrical Stimulation)
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

# Add modules to path
import sys
sys.path.insert(0, '.')

from modules.signal_generator import NeuralSignalGenerator
from modules.filters import AntiAliasingFilter, ADConverter
from modules.ica_processor import ICAProcessor
from modules.kalman_filter import MovementKalmanFilter

# Page config
st.set_page_config(
    page_title="NeuroBridge Signal Processing Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .stage-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #4a5568;
        border-left: 4px solid #667eea;
        padding-left: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .info-box {
        background-color: #e8f4f8;
        border-left: 4px solid #0ea5e9;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
    }
    .success-box {
        background-color: #ecfdf5;
        border-left: 4px solid #10b981;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🧠 NeuroBridge Signal Processing Pipeline</h1>', unsafe_allow_html=True)
st.markdown("""
<div class="info-box">
<strong>NeuroBridge</strong> creates a digital bypass of spinal cord injuries by processing neural signals 
from the brain and converting them into movement commands for Functional Electrical Stimulation (FES).
</div>
""", unsafe_allow_html=True)

# Sidebar controls
st.sidebar.header("⚙️ Pipeline Parameters")

st.sidebar.subheader("Signal Generation")
duration = st.sidebar.slider("Signal Duration (s)", 2.0, 10.0, 5.0, 0.5)
n_channels = st.sidebar.slider("Number of Channels", 4, 16, 8)
sampling_rate = st.sidebar.selectbox("Sampling Rate (Hz)", [500, 1000, 2000], index=1)

st.sidebar.subheader("Anti-Aliasing Filter")
cutoff_freq = st.sidebar.slider("Cutoff Frequency (Hz)", 50, 300, 150)
filter_order = st.sidebar.slider("Filter Order", 2, 8, 4)

st.sidebar.subheader("ADC Settings")
bit_depth = st.sidebar.selectbox("Bit Depth", [8, 12, 16, 24], index=2)

st.sidebar.subheader("ICA Settings")
n_components = st.sidebar.slider("ICA Components", 3, 10, 5)

st.sidebar.subheader("Kalman Filter")
process_noise = st.sidebar.slider("Process Noise", 0.01, 1.0, 0.1)
measurement_noise = st.sidebar.slider("Measurement Noise", 0.1, 5.0, 2.0)

# Generate button
if st.sidebar.button("🔄 Generate New Signals", type="primary"):
    st.session_state.regenerate = True
else:
    if 'regenerate' not in st.session_state:
        st.session_state.regenerate = True

# Process pipeline
@st.cache_data
def run_pipeline(duration, n_channels, sampling_rate, cutoff_freq, filter_order, 
                 bit_depth, n_components, process_noise, measurement_noise, _seed):
    """Run the complete signal processing pipeline."""
    
    # Stage 1: Generate raw signals
    gen = NeuralSignalGenerator(
        sampling_rate=sampling_rate,
        n_channels=n_channels,
        duration=duration
    )
    mixed_signals, true_sources = gen.generate_mixed_signals()
    t = gen.get_time_axis()
    
    # Stage 2: Anti-aliasing filter
    aa_filter = AntiAliasingFilter(
        sampling_rate=sampling_rate,
        cutoff_freq=cutoff_freq,
        filter_order=filter_order
    )
    filtered_signals = aa_filter.apply(mixed_signals)
    filter_freqs, filter_response = aa_filter.get_frequency_response()
    
    # Stage 3: ADC conversion
    adc = ADConverter(bit_depth=bit_depth)
    digital_codes, digital_signals = adc.convert(filtered_signals)
    quant_error = adc.get_quantization_error(filtered_signals)
    snr = adc.get_snr_db()
    
    # Stage 4: ICA decomposition
    ica = ICAProcessor(n_components=n_components)
    components = ica.fit_transform(digital_signals)
    classifications = ica.classify_components(components, sampling_rate)
    
    # Get clean motor signal
    if classifications['motor_intention']:
        motor_idx = classifications['motor_intention'][0]
    else:
        motor_idx = 0
    motor_signal = components[motor_idx]
    
    # Stage 5: Kalman filter
    kf = MovementKalmanFilter(
        dt=1/sampling_rate,
        process_noise=process_noise,
        measurement_noise=measurement_noise
    )
    kinematics = kf.filter_signal(motor_signal)
    commands = kf.get_movement_commands(kinematics)
    fes_params = kf.generate_fes_parameters(commands, kinematics['velocity'])
    
    return {
        't': t,
        'mixed_signals': mixed_signals,
        'true_sources': true_sources,
        'filtered_signals': filtered_signals,
        'filter_freqs': filter_freqs,
        'filter_response': filter_response,
        'digital_signals': digital_signals,
        'quant_error': quant_error,
        'snr': snr,
        'components': components,
        'classifications': classifications,
        'motor_signal': motor_signal,
        'motor_idx': motor_idx,
        'kinematics': kinematics,
        'commands': commands,
        'fes_params': fes_params
    }

# Run pipeline
if st.session_state.regenerate:
    seed = int(time.time() * 1000) % 10000
    st.session_state.seed = seed
    st.session_state.regenerate = False
else:
    seed = st.session_state.get('seed', 42)

with st.spinner("Processing neural signals through pipeline..."):
    results = run_pipeline(
        duration, n_channels, sampling_rate, cutoff_freq, filter_order,
        bit_depth, n_components, process_noise, measurement_noise, seed
    )

t = results['t']

# ============================================
# STAGE 1: Raw Neural Signals
# ============================================
st.markdown('<h2 class="stage-header">📡 Stage 1: Raw Neural Signal Recording</h2>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **What's happening:** Electrodes in the motor cortex record raw electrical activity from neurons.
    Each channel captures a mixture of multiple neural sources due to volume conduction.
    """)
    
    fig1 = make_subplots(rows=2, cols=1, 
                         subplot_titles=('Mixed Electrode Signals (as recorded)', 
                                        'True Underlying Sources (hidden)'),
                         vertical_spacing=0.15)
    
    colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe', '#43e97b', '#fa709a']
    
    # Mixed signals
    for i in range(min(4, results['mixed_signals'].shape[0])):
        offset = i * 300
        fig1.add_trace(
            go.Scatter(x=t, y=results['mixed_signals'][i] + offset,
                      name=f'Channel {i+1}', line=dict(color=colors[i], width=1)),
            row=1, col=1
        )
    
    # True sources
    source_names = list(results['true_sources'].keys())
    source_colors = ['#10b981', '#ef4444', '#f59e0b', '#6366f1', '#8b5cf6']
    for i, (name, sig) in enumerate(list(results['true_sources'].items())[:4]):
        norm_sig = sig / (np.max(np.abs(sig)) + 1e-10) * 100
        fig1.add_trace(
            go.Scatter(x=t, y=norm_sig + i*250, name=name.replace('_', ' ').title(),
                      line=dict(color=source_colors[i], width=1.5)),
            row=2, col=1
        )
    
    fig1.update_layout(height=500, showlegend=True, 
                       legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig1.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig1.update_yaxes(title_text="Amplitude (μV)", row=1, col=1)
    
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.metric("Channels", n_channels)
    st.metric("Sampling Rate", f"{sampling_rate} Hz")
    st.metric("Duration", f"{duration} s")
    st.metric("Total Samples", f"{len(t):,}")
    
    st.markdown("""
    <div class="info-box">
    <strong>Neural Sources:</strong>
    <ul>
        <li>🎯 Motor Intention (target signal)</li>
        <li>👁️ Eye Blinks (artifact)</li>
        <li>💪 Muscle Activity (artifact)</li>
        <li>⚡ 60Hz Power Line (noise)</li>
        <li>🔊 Background Neural Activity</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# STAGE 2: Anti-Aliasing Filter
# ============================================
st.markdown('<h2 class="stage-header">🔧 Stage 2: Anti-Aliasing Filter</h2>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown(f"""
    **What's happening:** Before digitization, we remove high-frequency noise (>{cutoff_freq} Hz) 
    and 60Hz power line interference to prevent aliasing artifacts.
    """)
    
    fig2 = make_subplots(rows=2, cols=1,
                         subplot_titles=('Signal Before vs After Filtering (Channel 1)',
                                        'Filter Frequency Response'),
                         vertical_spacing=0.2)
    
    # Before/After comparison
    ch = 0
    fig2.add_trace(
        go.Scatter(x=t[:1000], y=results['mixed_signals'][ch][:1000],
                  name='Before Filter', line=dict(color='#ef4444', width=1), opacity=0.7),
        row=1, col=1
    )
    fig2.add_trace(
        go.Scatter(x=t[:1000], y=results['filtered_signals'][ch][:1000],
                  name='After Filter', line=dict(color='#10b981', width=1.5)),
        row=1, col=1
    )
    
    # Frequency response
    fig2.add_trace(
        go.Scatter(x=results['filter_freqs'], y=results['filter_response'],
                  name='Filter Response', line=dict(color='#667eea', width=2),
                  fill='tozeroy', fillcolor='rgba(102, 126, 234, 0.2)'),
        row=2, col=1
    )
    fig2.add_vline(x=cutoff_freq, line_dash="dash", line_color="red",
                   annotation_text=f"Cutoff: {cutoff_freq}Hz", row=2, col=1)
    fig2.add_vline(x=60, line_dash="dot", line_color="orange",
                   annotation_text="60Hz Notch", row=2, col=1)
    
    fig2.update_layout(height=450, showlegend=True)
    fig2.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig2.update_xaxes(title_text="Frequency (Hz)", row=2, col=1)
    fig2.update_yaxes(title_text="Amplitude (μV)", row=1, col=1)
    fig2.update_yaxes(title_text="Magnitude (dB)", row=2, col=1)
    
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    st.metric("Cutoff Frequency", f"{cutoff_freq} Hz")
    st.metric("Filter Order", filter_order)
    st.metric("Filter Type", "Butterworth LP")
    st.metric("60Hz Notch", "Applied ✓")
    
    st.markdown("""
    <div class="info-box">
    <strong>Why Anti-Aliasing?</strong><br>
    Per the Nyquist theorem, frequencies above half the sampling rate 
    will "fold back" and create false signals. The anti-aliasing filter
    removes these before digitization.
    </div>
    """, unsafe_allow_html=True)

# ============================================
# STAGE 3: Analog-to-Digital Conversion
# ============================================
st.markdown('<h2 class="stage-header">🔢 Stage 3: Analog-to-Digital Conversion (ADC)</h2>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown(f"""
    **What's happening:** The continuous analog signal is quantized to {bit_depth}-bit discrete values 
    ({2**bit_depth:,} levels). This introduces small quantization errors.
    """)
    
    fig3 = make_subplots(rows=2, cols=1,
                         subplot_titles=('Analog vs Digital Signal (zoomed)',
                                        'Quantization Error'),
                         vertical_spacing=0.2)
    
    # Zoomed view to show quantization steps
    zoom_start = 1000
    zoom_end = 1100
    
    fig3.add_trace(
        go.Scatter(x=t[zoom_start:zoom_end], 
                  y=results['filtered_signals'][0][zoom_start:zoom_end],
                  name='Analog (filtered)', line=dict(color='#f59e0b', width=2)),
        row=1, col=1
    )
    fig3.add_trace(
        go.Scatter(x=t[zoom_start:zoom_end], 
                  y=results['digital_signals'][0][zoom_start:zoom_end],
                  name='Digital', line=dict(color='#10b981', width=1.5), 
                  mode='lines+markers', marker=dict(size=3)),
        row=1, col=1
    )
    
    # Quantization error
    fig3.add_trace(
        go.Scatter(x=t[:2000], y=results['quant_error'][0][:2000],
                  name='Quantization Error', line=dict(color='#ef4444', width=1),
                  fill='tozeroy', fillcolor='rgba(239, 68, 68, 0.2)'),
        row=2, col=1
    )
    
    fig3.update_layout(height=400, showlegend=True)
    fig3.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig3.update_yaxes(title_text="Amplitude (μV)", row=1, col=1)
    fig3.update_yaxes(title_text="Error (μV)", row=2, col=1)
    
    st.plotly_chart(fig3, use_container_width=True)

with col2:
    st.metric("Bit Depth", f"{bit_depth}-bit")
    st.metric("Quantization Levels", f"{2**bit_depth:,}")
    st.metric("Theoretical SNR", f"{results['snr']:.1f} dB")
    
    max_error = np.max(np.abs(results['quant_error']))
    st.metric("Max Quant. Error", f"{max_error:.3f} μV")
    
    st.markdown("""
    <div class="info-box">
    <strong>ADC Resolution:</strong><br>
    Higher bit depth = more quantization levels = smaller errors.
    16-bit at 1kHz is standard for neural recordings.
    </div>
    """, unsafe_allow_html=True)

# ============================================
# STAGE 4: ICA Decomposition
# ============================================
st.markdown('<h2 class="stage-header">🧩 Stage 4: Independent Component Analysis (ICA)</h2>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **What's happening:** ICA "unmixes" the electrode signals to separate independent sources.
    This isolates motor intention signals from eye blinks, muscle artifacts, and noise.
    """)
    
    fig4 = make_subplots(rows=1, cols=1)
    
    # Plot ICA components with classifications
    component_colors = {
        'motor_intention': '#10b981',
        'eye_blinks': '#ef4444',
        'muscle_artifact': '#f59e0b',
        'noise': '#9ca3af'
    }
    
    for i in range(min(5, results['components'].shape[0])):
        comp = results['components'][i]
        norm_comp = comp / (np.max(np.abs(comp)) + 1e-10) * 100
        
        # Determine component type
        comp_type = 'noise'
        for ctype, indices in results['classifications'].items():
            if i in indices:
                comp_type = ctype
                break
        
        label = f"IC {i+1} ({comp_type.replace('_', ' ').title()})"
        color = component_colors.get(comp_type, '#9ca3af')
        
        fig4.add_trace(
            go.Scatter(x=t, y=norm_comp + i*250, name=label,
                      line=dict(color=color, width=1.5 if comp_type == 'motor_intention' else 1))
        )
    
    fig4.update_layout(height=400, showlegend=True,
                       title="Separated Independent Components",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig4.update_xaxes(title_text="Time (s)")
    fig4.update_yaxes(title_text="Component Activity (normalized)")
    
    st.plotly_chart(fig4, use_container_width=True)

with col2:
    st.metric("ICA Components", n_components)
    st.metric("Motor Components", len(results['classifications']['motor_intention']))
    st.metric("Artifact Components", 
              len(results['classifications']['eye_blinks']) + len(results['classifications']['muscle_artifact']))
    
    st.markdown("""
    <div class="success-box">
    <strong>Component Classification:</strong>
    <ul>
        <li>🟢 Motor Intention: Keep</li>
        <li>🔴 Eye Blinks: Remove</li>
        <li>🟠 Muscle Artifacts: Remove</li>
        <li>⚪ Noise: Remove</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# STAGE 5: Kalman Filter
# ============================================
st.markdown('<h2 class="stage-header">📈 Stage 5: Kalman Filter - Movement Estimation</h2>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **What's happening:** The Kalman filter estimates smooth movement kinematics (position, velocity, acceleration) 
    from the noisy motor signal. This provides stable movement commands for FES.
    """)
    
    fig5 = make_subplots(rows=3, cols=1,
                         subplot_titles=('Motor Signal → Position Estimate',
                                        'Estimated Velocity',
                                        'Movement Commands for FES'),
                         vertical_spacing=0.12)
    
    # Motor signal and position
    motor_norm = results['motor_signal'] / (np.max(np.abs(results['motor_signal'])) + 1e-10)
    fig5.add_trace(
        go.Scatter(x=t, y=motor_norm, name='Motor Signal (ICA)',
                  line=dict(color='#9ca3af', width=1), opacity=0.5),
        row=1, col=1
    )
    
    pos_norm = results['kinematics']['position'] / (np.max(np.abs(results['kinematics']['position'])) + 1e-10)
    fig5.add_trace(
        go.Scatter(x=t, y=pos_norm, name='Kalman Position',
                  line=dict(color='#667eea', width=2)),
        row=1, col=1
    )
    
    # Uncertainty band
    unc = results['kinematics']['uncertainty']
    unc_norm = unc / (np.max(np.abs(results['kinematics']['position'])) + 1e-10)
    fig5.add_trace(
        go.Scatter(x=np.concatenate([t, t[::-1]]),
                  y=np.concatenate([pos_norm + unc_norm, (pos_norm - unc_norm)[::-1]]),
                  fill='toself', fillcolor='rgba(102, 126, 234, 0.2)',
                  line=dict(color='rgba(255,255,255,0)'), name='Uncertainty',
                  showlegend=True),
        row=1, col=1
    )
    
    # Velocity
    fig5.add_trace(
        go.Scatter(x=t, y=results['kinematics']['velocity'],
                  name='Velocity', line=dict(color='#f59e0b', width=2)),
        row=2, col=1
    )
    
    # Movement commands
    fig5.add_trace(
        go.Scatter(x=t, y=results['commands'], name='Stimulation Command',
                  fill='tozeroy', fillcolor='rgba(16, 185, 129, 0.5)',
                  line=dict(color='#10b981', width=2)),
        row=3, col=1
    )
    
    fig5.update_layout(height=500, showlegend=True)
    fig5.update_xaxes(title_text="Time (s)", row=3, col=1)
    
    st.plotly_chart(fig5, use_container_width=True)

with col2:
    st.metric("Process Noise", process_noise)
    st.metric("Measurement Noise", measurement_noise)
    
    movement_pct = np.mean(results['commands']) * 100
    st.metric("Movement Time", f"{movement_pct:.1f}%")
    
    st.markdown("""
    <div class="info-box">
    <strong>Kalman Filter Benefits:</strong>
    <ul>
        <li>Smooths noisy measurements</li>
        <li>Predicts future states</li>
        <li>Provides uncertainty estimates</li>
        <li>Optimal for real-time control</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# STAGE 6: FES Output
# ============================================
st.markdown('<h2 class="stage-header">⚡ Stage 6: FES Stimulation Parameters</h2>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **What's happening:** The extracted movement commands are converted to Functional Electrical Stimulation 
    parameters that directly stimulate muscles to produce movement.
    """)
    
    fig6 = make_subplots(rows=1, cols=1)
    
    fig6.add_trace(
        go.Scatter(x=t, y=results['fes_params']['pulse_amplitude_mA'],
                  name='Pulse Amplitude (mA)', line=dict(color='#ef4444', width=2))
    )
    fig6.add_trace(
        go.Scatter(x=t, y=results['fes_params']['frequency_Hz'],
                  name='Frequency (Hz)', line=dict(color='#667eea', width=2))
    )
    fig6.add_trace(
        go.Scatter(x=t, y=results['fes_params']['pulse_width_us'] / 10,
                  name='Pulse Width (μs/10)', line=dict(color='#10b981', width=2))
    )
    
    fig6.update_layout(height=300, showlegend=True,
                       title="FES Stimulation Parameters Over Time",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig6.update_xaxes(title_text="Time (s)")
    fig6.update_yaxes(title_text="Parameter Value")
    
    st.plotly_chart(fig6, use_container_width=True)

with col2:
    max_amp = np.max(results['fes_params']['pulse_amplitude_mA'])
    max_freq = np.max(results['fes_params']['frequency_Hz'])
    max_width = np.max(results['fes_params']['pulse_width_us'])
    
    st.metric("Max Amplitude", f"{max_amp:.1f} mA")
    st.metric("Max Frequency", f"{max_freq:.1f} Hz")
    st.metric("Max Pulse Width", f"{max_width:.0f} μs")
    
    st.markdown("""
    <div class="success-box">
    <strong>FES Parameters:</strong><br>
    These biphasic electrical pulses directly
    stimulate motor neurons to produce
    controlled muscle contractions,
    enabling movement!
    </div>
    """, unsafe_allow_html=True)

# ============================================
# Pipeline Summary
# ============================================
st.markdown("---")
st.markdown("## 🔄 Complete Pipeline Flow")

st.markdown("""
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   BRAIN SIDE    │    │  PROCESSING     │    │  SPINAL SIDE    │
│   IMPLANT       │    │  UNIT           │    │  IMPLANT        │
├─────────────────┤    ├─────────────────┤    ├─────────────────┤
│                 │    │                 │    │                 │
│ Motor Cortex    │───►│ Anti-Aliasing   │    │ Digital         │
│ Electrodes      │    │ Filter          │    │ Bridge          │
│                 │    │       │         │    │       │         │
│ Raw Analog      │    │       ▼         │    │       ▼         │
│ Signals         │    │ ADC (16-bit)    │    │ FES             │
│                 │    │       │         │    │ Stimulator      │
│                 │    │       ▼         │    │                 │
│                 │    │ ICA             │───►│ Muscle          │
│                 │    │ Decomposition   │    │ Activation      │
│                 │    │       │         │    │                 │
│                 │    │       ▼         │    │ MOVEMENT!       │
│                 │    │ Kalman Filter   │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```
""")

st.markdown("""
<div class="success-box">
<strong>🎯 Result:</strong> NeuroBridge successfully extracts movement intention from noisy brain signals
and converts them to precise electrical stimulation commands, bypassing the spinal cord injury
and restoring voluntary movement control.
</div>
""", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.caption("NeuroBridge Signal Processing Demo | Explorer Vision 2026")

