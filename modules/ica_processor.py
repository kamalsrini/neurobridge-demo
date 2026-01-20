"""
Independent Component Analysis (ICA) Processor.

ICA separates mixed brain signals into independent source components.
It "unmixes" the electrode recordings to isolate:
- Motor intention signals (what we want)
- Eye blink artifacts (to remove)
- Muscle artifacts (to remove)
- Other noise sources (to remove)

This is crucial for extracting clean motor commands from noisy brain recordings.
"""

import numpy as np
from sklearn.decomposition import FastICA
from scipy import stats
from typing import Tuple, Dict, List


class ICAProcessor:
    """
    Independent Component Analysis for neural signal decomposition.
    
    Uses the FastICA algorithm to separate mixed signals into statistically
    independent source components. The algorithm exploits the fact that 
    independent sources have different statistical properties (non-Gaussianity)
    that can be used to separate them.
    """
    
    def __init__(self, 
                 n_components: int = None,
                 max_iter: int = 1000,
                 random_state: int = 42):
        """
        Initialize the ICA processor.
        
        Args:
            n_components: Number of independent components to extract
            max_iter: Maximum iterations for FastICA
            random_state: Random seed for reproducibility
        """
        self.n_components = n_components
        self.ica = FastICA(
            n_components=n_components,
            max_iter=max_iter,
            random_state=random_state,
            whiten='unit-variance'
        )
        self.fitted = False
        self.mixing_matrix_ = None
        self.unmixing_matrix_ = None
        
    def fit_transform(self, mixed_signals: np.ndarray) -> np.ndarray:
        """
        Decompose mixed signals into independent components.
        
        Args:
            mixed_signals: Mixed electrode recordings (n_channels, n_samples)
            
        Returns:
            Independent components (n_components, n_samples)
        """
        # ICA expects (n_samples, n_features)
        sources = self.ica.fit_transform(mixed_signals.T).T
        
        self.fitted = True
        self.mixing_matrix_ = self.ica.mixing_
        self.unmixing_matrix_ = self.ica.components_
        
        return sources
    
    def classify_components(self, 
                           components: np.ndarray, 
                           sampling_rate: int = 1000) -> Dict[str, List[int]]:
        """
        Automatically classify ICA components by their characteristics.
        
        Uses heuristics based on:
        - Kurtosis (eye blinks have high kurtosis - sparse, large deflections)
        - Frequency content (motor signals in beta/gamma, noise is broadband)
        - Temporal variance patterns
        
        Args:
            components: ICA components (n_components, n_samples)
            sampling_rate: Sampling rate for frequency analysis
            
        Returns:
            Dict mapping component types to lists of component indices
        """
        n_components = components.shape[0]
        classifications = {
            'motor_intention': [],
            'eye_blinks': [],
            'muscle_artifact': [],
            'noise': []
        }
        
        component_scores = []
        
        for i in range(n_components):
            comp = components[i]
            
            # Compute features
            kurtosis = stats.kurtosis(comp)
            
            # Power spectral density
            fft = np.fft.rfft(comp)
            freqs = np.fft.rfftfreq(len(comp), 1/sampling_rate)
            psd = np.abs(fft) ** 2
            
            # Band powers
            delta_mask = freqs < 4
            beta_mask = (freqs >= 13) & (freqs <= 30)
            gamma_mask = (freqs >= 30) & (freqs <= 100)
            high_mask = freqs > 100
            
            delta_power = np.sum(psd[delta_mask])
            beta_power = np.sum(psd[beta_mask])
            gamma_power = np.sum(psd[gamma_mask])
            high_power = np.sum(psd[high_mask])
            total_power = np.sum(psd)
            
            # Relative powers
            beta_rel = beta_power / total_power if total_power > 0 else 0
            gamma_rel = gamma_power / total_power if total_power > 0 else 0
            high_rel = high_power / total_power if total_power > 0 else 0
            delta_rel = delta_power / total_power if total_power > 0 else 0
            
            # Classification heuristics
            score = {
                'idx': i,
                'kurtosis': kurtosis,
                'beta_rel': beta_rel,
                'gamma_rel': gamma_rel,
                'high_rel': high_rel,
                'delta_rel': delta_rel,
                'motor_score': beta_rel + gamma_rel * 1.5,  # Motor signals have beta desync + gamma
                'blink_score': kurtosis * delta_rel,  # Eye blinks: high kurtosis, low freq
                'muscle_score': high_rel,  # Muscle artifacts: high frequency
            }
            component_scores.append(score)
        
        # Classify based on scores
        # Sort by motor score and take top ones as motor
        scores_sorted = sorted(component_scores, key=lambda x: x['motor_score'], reverse=True)
        n_motor = max(1, n_components // 3)
        motor_indices = [s['idx'] for s in scores_sorted[:n_motor]]
        
        # Classify remaining
        for score in component_scores:
            idx = score['idx']
            if idx in motor_indices:
                classifications['motor_intention'].append(idx)
            elif score['kurtosis'] > 3 and score['delta_rel'] > 0.3:
                classifications['eye_blinks'].append(idx)
            elif score['high_rel'] > 0.3:
                classifications['muscle_artifact'].append(idx)
            else:
                classifications['noise'].append(idx)
                
        return classifications
    
    def reconstruct_clean_signal(self, 
                                 components: np.ndarray,
                                 keep_indices: List[int]) -> np.ndarray:
        """
        Reconstruct signals using only selected (clean) components.
        
        Args:
            components: All ICA components
            keep_indices: Indices of components to keep
            
        Returns:
            Reconstructed clean signals (n_channels, n_samples)
        """
        if not self.fitted:
            raise ValueError("Must call fit_transform first")
            
        # Zero out unwanted components
        clean_components = np.zeros_like(components)
        clean_components[keep_indices] = components[keep_indices]
        
        # Reconstruct using mixing matrix
        reconstructed = self.mixing_matrix_ @ clean_components
        
        return reconstructed
    
    def get_component_contribution(self, component_idx: int) -> np.ndarray:
        """
        Get how much a single component contributes to each channel.
        
        Args:
            component_idx: Index of the component
            
        Returns:
            Contribution weights for each channel
        """
        if not self.fitted:
            raise ValueError("Must call fit_transform first")
            
        return self.mixing_matrix_[:, component_idx]


def demo():
    """Demo ICA decomposition."""
    import matplotlib.pyplot as plt
    from signal_generator import NeuralSignalGenerator
    from filters import AntiAliasingFilter, ADConverter
    
    # Generate signals
    gen = NeuralSignalGenerator(duration=5.0, n_channels=8)
    mixed, true_sources = gen.generate_mixed_signals()
    t = gen.get_time_axis()
    
    # Filter
    aa_filter = AntiAliasingFilter(gen.get_sampling_rate())
    filtered = aa_filter.apply(mixed)
    
    # ADC
    adc = ADConverter()
    _, digital = adc.convert(filtered)
    
    # ICA
    ica = ICAProcessor(n_components=5)
    components = ica.fit_transform(digital)
    
    # Classify
    classifications = ica.classify_components(components, gen.get_sampling_rate())
    print("Component classifications:", classifications)
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Original sources
    axes[0].set_title('True Sources (Ground Truth)')
    for i, (name, sig) in enumerate(list(true_sources.items())[:3]):
        normalized = sig / (np.max(np.abs(sig)) + 1e-10)
        axes[0].plot(t, normalized + i*2.5, label=name)
    axes[0].legend(loc='upper right')
    axes[0].set_ylabel('Normalized Amplitude')
    
    # Mixed signals
    axes[1].set_title('Mixed Electrode Signals')
    for i in range(min(3, mixed.shape[0])):
        normalized = mixed[i] / (np.max(np.abs(mixed[i])) + 1e-10)
        axes[1].plot(t, normalized + i*2.5, label=f'Ch {i+1}')
    axes[1].legend(loc='upper right')
    axes[1].set_ylabel('Normalized Amplitude')
    
    # ICA components
    axes[2].set_title('ICA Recovered Components')
    for i in range(min(3, components.shape[0])):
        normalized = components[i] / (np.max(np.abs(components[i])) + 1e-10)
        label = 'Motor' if i in classifications['motor_intention'] else f'IC {i+1}'
        axes[2].plot(t, normalized + i*2.5, label=label)
    axes[2].legend(loc='upper right')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Normalized Amplitude')
    
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    demo()

