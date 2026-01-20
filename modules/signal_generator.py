"""
Neural Signal Generator
Simulates raw analog signals from brain electrodes in the motor cortex.
These signals represent the electrical activity of neurons firing during movement intention.
"""

import numpy as np
from typing import Tuple, Dict


class NeuralSignalGenerator:
    """
    Generates simulated multi-channel neural signals mimicking motor cortex activity.
    
    The signals include:
    - Motor intention signals (the actual movement commands)
    - Eye blink artifacts (common EEG contamination)
    - Muscle artifacts (EMG contamination)  
    - 60Hz power line noise
    - Random neural background noise
    """
    
    def __init__(self, 
                 sampling_rate: int = 1000,  # 1 kHz sampling rate
                 n_channels: int = 8,
                 duration: float = 5.0):
        """
        Initialize the signal generator.
        
        Args:
            sampling_rate: Samples per second (Hz)
            n_channels: Number of electrode channels
            duration: Signal duration in seconds
        """
        self.fs = sampling_rate
        self.n_channels = n_channels
        self.duration = duration
        self.n_samples = int(sampling_rate * duration)
        self.t = np.linspace(0, duration, self.n_samples)
        
    def generate_motor_signal(self, movement_times: list = None) -> np.ndarray:
        """
        Generate motor intention signals.
        These represent the neural firing patterns when the user intends to move.
        
        Args:
            movement_times: List of (start_time, duration) tuples for movements
            
        Returns:
            Motor signal array (n_samples,)
        """
        if movement_times is None:
            # Default: movements at 1s, 2.5s, and 4s
            movement_times = [(1.0, 0.5), (2.5, 0.8), (4.0, 0.4)]
            
        signal = np.zeros(self.n_samples)
        
        for start, dur in movement_times:
            # Create a burst of neural activity during movement
            start_idx = int(start * self.fs)
            end_idx = int((start + dur) * self.fs)
            
            if end_idx > self.n_samples:
                end_idx = self.n_samples
                
            # Movement intention: beta desynchronization + gamma burst
            t_segment = self.t[start_idx:end_idx] - start
            
            # Beta band (13-30 Hz) - decreases during movement
            beta = -0.5 * np.sin(2 * np.pi * 20 * t_segment)
            
            # Gamma band (30-100 Hz) - increases during movement
            gamma = 0.8 * np.sin(2 * np.pi * 50 * t_segment) * np.exp(-t_segment/dur)
            
            # Envelope for smooth onset/offset
            envelope = np.sin(np.pi * t_segment / dur) ** 2
            
            signal[start_idx:end_idx] = (beta + gamma) * envelope * 50
            
        return signal
    
    def generate_eye_blink_artifact(self, blink_times: list = None) -> np.ndarray:
        """
        Generate eye blink artifacts.
        Eye blinks create large, slow deflections that contaminate EEG recordings.
        
        Args:
            blink_times: List of blink occurrence times
            
        Returns:
            Eye blink artifact array (n_samples,)
        """
        if blink_times is None:
            # Random blinks every 2-4 seconds
            blink_times = [0.5, 2.0, 3.8]
            
        signal = np.zeros(self.n_samples)
        
        for blink_time in blink_times:
            blink_idx = int(blink_time * self.fs)
            blink_duration = int(0.25 * self.fs)  # 250ms blink
            
            if blink_idx + blink_duration > self.n_samples:
                continue
                
            # Blink waveform: sharp rise, slow decay
            t_blink = np.arange(blink_duration) / self.fs
            blink_wave = 100 * np.exp(-t_blink / 0.05) * np.sin(np.pi * t_blink / 0.25)
            
            signal[blink_idx:blink_idx + blink_duration] = blink_wave
            
        return signal
    
    def generate_muscle_artifact(self) -> np.ndarray:
        """
        Generate muscle (EMG) artifacts.
        Muscle activity creates high-frequency contamination.
        
        Returns:
            Muscle artifact array (n_samples,)
        """
        # High frequency noise bursts (20-200 Hz)
        muscle = np.random.randn(self.n_samples) * 5
        
        # Add some structure - muscle activity tends to come in bursts
        burst_envelope = np.zeros(self.n_samples)
        for _ in range(3):
            burst_start = np.random.randint(0, self.n_samples - 500)
            burst_len = np.random.randint(200, 500)
            burst_envelope[burst_start:burst_start + burst_len] = 1
            
        return muscle * burst_envelope
    
    def generate_powerline_noise(self) -> np.ndarray:
        """
        Generate 60 Hz power line interference.
        This is ubiquitous in neural recordings near electrical equipment.
        
        Returns:
            Power line noise array (n_samples,)
        """
        return 15 * np.sin(2 * np.pi * 60 * self.t)
    
    def generate_background_noise(self) -> np.ndarray:
        """
        Generate neural background noise.
        This represents the aggregate activity of many neurons.
        
        Returns:
            Background noise array (n_samples,)
        """
        # Pink noise (1/f) is more realistic for neural data
        white = np.random.randn(self.n_samples)
        
        # Simple 1/f approximation
        freqs = np.fft.fftfreq(self.n_samples, 1/self.fs)
        pink_filter = np.where(freqs != 0, 1/np.sqrt(np.abs(freqs)), 1)
        pink_filter[0] = 0  # Remove DC
        
        pink = np.real(np.fft.ifft(np.fft.fft(white) * pink_filter))
        return pink * 10
    
    def generate_mixed_signals(self) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Generate multi-channel mixed signals as recorded by electrodes.
        Each channel sees a different mixture of all sources.
        
        Returns:
            Tuple of:
                - mixed_signals: (n_channels, n_samples) array
                - sources: Dict mapping source names to their signals
        """
        # Generate individual sources
        sources = {
            'motor_intention': self.generate_motor_signal(),
            'eye_blinks': self.generate_eye_blink_artifact(),
            'muscle_artifact': self.generate_muscle_artifact(),
            'powerline': self.generate_powerline_noise(),
            'background': self.generate_background_noise()
        }
        
        # Create mixing matrix - how each source contributes to each channel
        # This simulates volume conduction in the brain
        np.random.seed(42)  # Reproducible mixing
        mixing_matrix = np.random.randn(self.n_channels, len(sources))
        
        # Make motor signal stronger in certain channels (like it would be over motor cortex)
        mixing_matrix[0:3, 0] *= 2.0  # Channels 0-2 have stronger motor signals
        
        # Eye blinks affect frontal channels more
        mixing_matrix[0:2, 1] *= 3.0
        
        # Stack sources
        source_matrix = np.vstack([sources[k] for k in sources.keys()])
        
        # Mix signals
        mixed_signals = mixing_matrix @ source_matrix
        
        # Add channel-specific noise
        mixed_signals += np.random.randn(*mixed_signals.shape) * 3
        
        return mixed_signals, sources
    
    def get_time_axis(self) -> np.ndarray:
        """Return the time axis for plotting."""
        return self.t
    
    def get_sampling_rate(self) -> int:
        """Return the sampling rate."""
        return self.fs


def demo():
    """Demo the signal generator."""
    import matplotlib.pyplot as plt
    
    gen = NeuralSignalGenerator(duration=5.0, n_channels=8)
    mixed, sources = gen.generate_mixed_signals()
    t = gen.get_time_axis()
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    # Plot sources
    axes[0].set_title('Original Sources (Ground Truth)')
    for i, (name, sig) in enumerate(sources.items()):
        axes[0].plot(t, sig + i*200, label=name)
    axes[0].legend()
    axes[0].set_ylabel('Amplitude (μV)')
    
    # Plot mixed signals
    axes[1].set_title('Mixed Signals (As Recorded by Electrodes)')
    for i in range(min(4, mixed.shape[0])):
        axes[1].plot(t, mixed[i] + i*300, label=f'Ch {i+1}')
    axes[1].legend()
    axes[1].set_ylabel('Amplitude (μV)')
    
    # Focus on one channel
    axes[2].set_title('Single Channel Detail (Ch 1)')
    axes[2].plot(t, mixed[0])
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Amplitude (μV)')
    
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    demo()

