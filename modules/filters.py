"""
Signal Filtering Module
Implements Anti-Aliasing Filter and Analog-to-Digital Conversion (ADC).

The Anti-Aliasing Filter removes high-frequency noise before digital sampling
to prevent aliasing artifacts (per Nyquist theorem).

The ADC converts continuous analog signals to discrete digital values.
"""

import numpy as np
from scipy import signal
from typing import Tuple


class AntiAliasingFilter:
    """
    Anti-Aliasing Low-Pass Filter.
    
    Uses a Butterworth filter design for maximally flat passband response.
    This filter removes frequencies above the Nyquist frequency to prevent
    aliasing when the signal is digitized.
    """
    
    def __init__(self, 
                 sampling_rate: int = 1000,
                 cutoff_freq: float = 200.0,
                 filter_order: int = 4):
        """
        Initialize the anti-aliasing filter.
        
        Args:
            sampling_rate: Original sampling rate (Hz)
            cutoff_freq: Cutoff frequency for low-pass filter (Hz)
            filter_order: Butterworth filter order (higher = sharper cutoff)
        """
        self.fs = sampling_rate
        self.cutoff = cutoff_freq
        self.order = filter_order
        
        # Design Butterworth low-pass filter
        nyquist = sampling_rate / 2
        normalized_cutoff = cutoff_freq / nyquist
        
        self.b, self.a = signal.butter(
            filter_order, 
            normalized_cutoff, 
            btype='low',
            analog=False
        )
        
        # Also create a notch filter for 60Hz power line
        notch_freq = 60.0
        Q = 30.0  # Quality factor
        self.b_notch, self.a_notch = signal.iirnotch(
            notch_freq / nyquist,
            Q
        )
        
    def apply(self, data: np.ndarray, remove_powerline: bool = True) -> np.ndarray:
        """
        Apply the anti-aliasing filter to the data.
        
        Args:
            data: Input signal (1D or 2D with channels as rows)
            remove_powerline: Whether to also apply 60Hz notch filter
            
        Returns:
            Filtered signal with same shape as input
        """
        # Apply notch filter first if requested
        if remove_powerline:
            if data.ndim == 1:
                data = signal.filtfilt(self.b_notch, self.a_notch, data)
            else:
                data = np.array([
                    signal.filtfilt(self.b_notch, self.a_notch, ch) 
                    for ch in data
                ])
        
        # Apply low-pass filter
        if data.ndim == 1:
            return signal.filtfilt(self.b, self.a, data)
        else:
            return np.array([
                signal.filtfilt(self.b, self.a, ch) 
                for ch in data
            ])
    
    def get_frequency_response(self, n_points: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the frequency response of the filter.
        
        Args:
            n_points: Number of frequency points
            
        Returns:
            Tuple of (frequencies, magnitude_response_dB)
        """
        w, h = signal.freqz(self.b, self.a, worN=n_points)
        frequencies = w * self.fs / (2 * np.pi)
        magnitude_db = 20 * np.log10(np.abs(h) + 1e-10)
        return frequencies, magnitude_db


class ADConverter:
    """
    Analog-to-Digital Converter Simulation.
    
    Converts continuous analog signals to discrete digital values.
    Simulates the quantization process that occurs in real ADC hardware.
    """
    
    def __init__(self,
                 bit_depth: int = 16,
                 voltage_range: Tuple[float, float] = (-500.0, 500.0)):
        """
        Initialize the ADC.
        
        Args:
            bit_depth: Number of bits for quantization (e.g., 16-bit = 65536 levels)
            voltage_range: Min and max input voltage (μV)
        """
        self.bit_depth = bit_depth
        self.v_min, self.v_max = voltage_range
        self.n_levels = 2 ** bit_depth
        self.resolution = (self.v_max - self.v_min) / self.n_levels
        
    def convert(self, analog_signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert analog signal to digital.
        
        Args:
            analog_signal: Continuous analog signal
            
        Returns:
            Tuple of:
                - digital_codes: Integer quantization levels
                - digital_voltage: Reconstructed voltage values
        """
        # Clip to voltage range
        clipped = np.clip(analog_signal, self.v_min, self.v_max)
        
        # Normalize to 0-1 range
        normalized = (clipped - self.v_min) / (self.v_max - self.v_min)
        
        # Quantize to integer levels
        digital_codes = np.round(normalized * (self.n_levels - 1)).astype(np.int32)
        
        # Convert back to voltage (this is what the digital system sees)
        digital_voltage = (digital_codes / (self.n_levels - 1)) * (self.v_max - self.v_min) + self.v_min
        
        return digital_codes, digital_voltage
    
    def get_quantization_error(self, analog_signal: np.ndarray) -> np.ndarray:
        """
        Calculate the quantization error.
        
        Args:
            analog_signal: Original analog signal
            
        Returns:
            Quantization error (difference between analog and digital)
        """
        _, digital = self.convert(analog_signal)
        clipped = np.clip(analog_signal, self.v_min, self.v_max)
        return clipped - digital
    
    def get_snr_db(self) -> float:
        """
        Calculate theoretical Signal-to-Noise Ratio for this ADC.
        
        Returns:
            SNR in decibels
        """
        # Theoretical SNR = 6.02 * N + 1.76 dB
        return 6.02 * self.bit_depth + 1.76


def demo():
    """Demo the filters."""
    import matplotlib.pyplot as plt
    
    # Create test signal with multiple frequency components
    fs = 1000
    t = np.linspace(0, 1, fs)
    
    # Signal: 10Hz (keep) + 50Hz (keep) + 300Hz (remove) + 60Hz powerline
    test_signal = (
        50 * np.sin(2 * np.pi * 10 * t) +   # Low freq - keep
        30 * np.sin(2 * np.pi * 50 * t) +   # Mid freq - keep
        40 * np.sin(2 * np.pi * 300 * t) +  # High freq - remove
        20 * np.sin(2 * np.pi * 60 * t)     # Power line - remove
    )
    
    # Apply filter
    aa_filter = AntiAliasingFilter(fs, cutoff_freq=150)
    filtered = aa_filter.apply(test_signal)
    
    # ADC conversion
    adc = ADConverter(bit_depth=16)
    digital_codes, digital_voltage = adc.convert(filtered)
    quant_error = adc.get_quantization_error(filtered)
    
    # Plot
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    
    axes[0].set_title('Original Signal (with 60Hz noise and high-frequency content)')
    axes[0].plot(t[:500], test_signal[:500])
    axes[0].set_ylabel('Amplitude (μV)')
    
    axes[1].set_title('After Anti-Aliasing Filter (60Hz and >150Hz removed)')
    axes[1].plot(t[:500], filtered[:500])
    axes[1].set_ylabel('Amplitude (μV)')
    
    axes[2].set_title('After ADC (16-bit quantization)')
    axes[2].plot(t[:500], digital_voltage[:500])
    axes[2].set_ylabel('Amplitude (μV)')
    
    axes[3].set_title('Quantization Error')
    axes[3].plot(t[:500], quant_error[:500])
    axes[3].set_ylabel('Error (μV)')
    axes[3].set_xlabel('Time (s)')
    
    plt.tight_layout()
    plt.show()
    
    # Frequency response
    freqs, mag = aa_filter.get_frequency_response()
    plt.figure(figsize=(10, 4))
    plt.plot(freqs, mag)
    plt.axvline(150, color='r', linestyle='--', label='Cutoff (150 Hz)')
    plt.axvline(60, color='g', linestyle='--', label='60 Hz (notch)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude (dB)')
    plt.title('Anti-Aliasing Filter Frequency Response')
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    demo()

