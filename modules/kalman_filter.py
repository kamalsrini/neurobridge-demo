"""
Kalman Filter for Movement State Estimation.

The Kalman filter estimates the kinematic state of intended movement from
noisy neural observations. It provides:
- Smooth position and velocity estimates
- Prediction of future states
- Optimal fusion of noisy measurements

This is essential for converting neural activity into stable, smooth
movement commands for the FES (Functional Electrical Stimulation) system.
"""

import numpy as np
from typing import Tuple, List, Dict


class MovementKalmanFilter:
    """
    Kalman filter for estimating movement kinematics from neural features.
    
    State vector: [position, velocity, acceleration]
    The filter predicts smooth movement trajectories from noisy neural inputs.
    """
    
    def __init__(self,
                 dt: float = 0.001,  # Time step (1ms for 1kHz sampling)
                 process_noise: float = 0.1,
                 measurement_noise: float = 1.0):
        """
        Initialize the Kalman filter.
        
        Args:
            dt: Time step between samples
            process_noise: Process noise variance (how much state can change)
            measurement_noise: Measurement noise variance (how noisy are observations)
        """
        self.dt = dt
        
        # State: [position, velocity, acceleration]
        self.n_states = 3
        
        # State transition matrix (constant acceleration model)
        # x(k+1) = A * x(k)
        self.A = np.array([
            [1, dt, 0.5*dt**2],  # pos = pos + vel*dt + 0.5*acc*dt^2
            [0, 1, dt],          # vel = vel + acc*dt
            [0, 0, 1]            # acc = acc (constant)
        ])
        
        # Measurement matrix (we observe noisy position-like signals)
        self.H = np.array([[1, 0, 0]])  # We observe position
        
        # Process noise covariance
        q = process_noise
        self.Q = np.array([
            [dt**4/4, dt**3/2, dt**2/2],
            [dt**3/2, dt**2,   dt],
            [dt**2/2, dt,      1]
        ]) * q
        
        # Measurement noise covariance
        self.R = np.array([[measurement_noise]])
        
        # Initial state and covariance
        self.x = np.zeros((self.n_states, 1))
        self.P = np.eye(self.n_states) * 1000  # High initial uncertainty
        
        # Storage for smoothed estimates
        self.state_history = []
        self.covariance_history = []
        
    def reset(self):
        """Reset the filter state."""
        self.x = np.zeros((self.n_states, 1))
        self.P = np.eye(self.n_states) * 1000
        self.state_history = []
        self.covariance_history = []
        
    def predict(self) -> np.ndarray:
        """
        Predict the next state based on motion model.
        
        Returns:
            Predicted state vector
        """
        # Predict state
        self.x = self.A @ self.x
        
        # Predict covariance
        self.P = self.A @ self.P @ self.A.T + self.Q
        
        return self.x.flatten()
    
    def update(self, measurement: float) -> np.ndarray:
        """
        Update state estimate with new measurement.
        
        Args:
            measurement: New observation (e.g., neural activity level)
            
        Returns:
            Updated state estimate
        """
        z = np.array([[measurement]])
        
        # Innovation (measurement residual)
        y = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state
        self.x = self.x + K @ y
        
        # Update covariance
        I = np.eye(self.n_states)
        self.P = (I - K @ self.H) @ self.P
        
        # Store history
        self.state_history.append(self.x.flatten().copy())
        self.covariance_history.append(self.P.diagonal().copy())
        
        return self.x.flatten()
    
    def filter_signal(self, observations: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Apply Kalman filter to entire signal.
        
        Args:
            observations: Array of noisy measurements
            
        Returns:
            Dict with position, velocity, acceleration estimates and uncertainties
        """
        self.reset()
        
        n_samples = len(observations)
        positions = np.zeros(n_samples)
        velocities = np.zeros(n_samples)
        accelerations = np.zeros(n_samples)
        uncertainties = np.zeros(n_samples)
        
        for i, obs in enumerate(observations):
            self.predict()
            state = self.update(obs)
            
            positions[i] = state[0]
            velocities[i] = state[1]
            accelerations[i] = state[2]
            uncertainties[i] = np.sqrt(self.P[0, 0])  # Position uncertainty
            
        return {
            'position': positions,
            'velocity': velocities,
            'acceleration': accelerations,
            'uncertainty': uncertainties
        }
    
    def get_movement_commands(self, 
                             kinematics: Dict[str, np.ndarray],
                             threshold: float = 0.5) -> np.ndarray:
        """
        Convert kinematics to movement commands for FES.
        
        Args:
            kinematics: Dict with position, velocity, acceleration
            threshold: Movement detection threshold
            
        Returns:
            Binary movement commands (1 = stimulate, 0 = rest)
        """
        # Use velocity magnitude as movement indicator
        velocity = kinematics['velocity']
        
        # Normalize and threshold
        v_norm = np.abs(velocity)
        v_max = np.max(v_norm) if np.max(v_norm) > 0 else 1
        v_norm = v_norm / v_max
        
        # Generate movement commands
        commands = (v_norm > threshold).astype(float)
        
        # Smooth commands (avoid rapid on/off)
        from scipy.ndimage import uniform_filter1d
        commands = uniform_filter1d(commands, size=50)
        commands = (commands > 0.3).astype(float)
        
        return commands
    
    def generate_fes_parameters(self, 
                               commands: np.ndarray,
                               velocity: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Generate FES stimulation parameters from movement commands.
        
        Args:
            commands: Binary movement commands
            velocity: Estimated velocity
            
        Returns:
            Dict with pulse_amplitude, pulse_width, frequency for FES
        """
        # Map velocity to stimulation intensity
        v_norm = np.abs(velocity)
        v_max = np.max(v_norm) if np.max(v_norm) > 0 else 1
        intensity = v_norm / v_max
        
        # FES parameters
        # Pulse amplitude: 0-50 mA based on intensity
        pulse_amplitude = commands * intensity * 50
        
        # Pulse width: 100-500 μs based on intensity
        pulse_width = 100 + commands * intensity * 400
        
        # Frequency: 20-60 Hz (higher for stronger contractions)
        frequency = 20 + commands * intensity * 40
        
        return {
            'pulse_amplitude_mA': pulse_amplitude,
            'pulse_width_us': pulse_width,
            'frequency_Hz': frequency
        }


def demo():
    """Demo Kalman filtering for movement estimation."""
    import matplotlib.pyplot as plt
    from signal_generator import NeuralSignalGenerator
    from filters import AntiAliasingFilter, ADConverter
    from ica_processor import ICAProcessor
    
    # Generate and process signals
    gen = NeuralSignalGenerator(duration=5.0, n_channels=8)
    mixed, true_sources = gen.generate_mixed_signals()
    t = gen.get_time_axis()
    
    # Filter and digitize
    aa_filter = AntiAliasingFilter(gen.get_sampling_rate())
    filtered = aa_filter.apply(mixed)
    adc = ADConverter()
    _, digital = adc.convert(filtered)
    
    # ICA decomposition
    ica = ICAProcessor(n_components=5)
    components = ica.fit_transform(digital)
    classifications = ica.classify_components(components, gen.get_sampling_rate())
    
    # Get motor component
    if classifications['motor_intention']:
        motor_idx = classifications['motor_intention'][0]
        motor_signal = components[motor_idx]
    else:
        motor_signal = components[0]
    
    # Apply Kalman filter
    kf = MovementKalmanFilter(
        dt=1/gen.get_sampling_rate(),
        process_noise=0.1,
        measurement_noise=2.0
    )
    
    kinematics = kf.filter_signal(motor_signal)
    commands = kf.get_movement_commands(kinematics)
    fes_params = kf.generate_fes_parameters(commands, kinematics['velocity'])
    
    # Plot
    fig, axes = plt.subplots(5, 1, figsize=(14, 12))
    
    axes[0].set_title('Motor Signal (from ICA)')
    axes[0].plot(t, motor_signal, alpha=0.7, label='Raw ICA motor component')
    axes[0].set_ylabel('Amplitude')
    axes[0].legend()
    
    axes[1].set_title('Kalman Filter: Position Estimate')
    axes[1].plot(t, kinematics['position'], label='Estimated position')
    axes[1].fill_between(t, 
                         kinematics['position'] - kinematics['uncertainty'],
                         kinematics['position'] + kinematics['uncertainty'],
                         alpha=0.3, label='Uncertainty')
    axes[1].legend()
    axes[1].set_ylabel('Position')
    
    axes[2].set_title('Kalman Filter: Velocity Estimate')
    axes[2].plot(t, kinematics['velocity'], color='orange')
    axes[2].set_ylabel('Velocity')
    
    axes[3].set_title('Movement Commands (for FES)')
    axes[3].fill_between(t, 0, commands, alpha=0.7, color='green', label='Stimulate')
    axes[3].set_ylabel('Command')
    axes[3].legend()
    
    axes[4].set_title('FES Stimulation Parameters')
    axes[4].plot(t, fes_params['pulse_amplitude_mA'], label='Amplitude (mA)', alpha=0.8)
    axes[4].plot(t, fes_params['frequency_Hz'], label='Frequency (Hz)', alpha=0.8)
    axes[4].legend()
    axes[4].set_xlabel('Time (s)')
    axes[4].set_ylabel('Parameter Value')
    
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    demo()

