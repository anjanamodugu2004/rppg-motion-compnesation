import numpy as np
from scipy import signal
import yaml

class AdaptiveFilter:
    """Adaptive filter for rPPG signal processing"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['signal_processing']['filtering']
        
        # Default parameters
        self.filter_type = 'lms'  # Options: lms, rls, kalman
        self.filter_length = 10
        self.step_size = 0.1  # For LMS
        self.forgetting_factor = 0.99  # For RLS
        self.process_noise = 0.01  # For Kalman
        self.measurement_noise = 0.1  # For Kalman
    
    def filter(self, signal_data, reference=None, motion_magnitude=None):
        """Apply adaptive filtering to the input signal
        
        Args:
            signal_data: Input signal
            reference: Optional reference signal (e.g., motion signal)
            motion_magnitude: Optional motion magnitude for parameter adjustment
            
        Returns:
            Filtered signal
        """
        # Adjust parameters based on motion magnitude if provided
        if motion_magnitude is not None:
            self._adjust_parameters(motion_magnitude)
        
        # If no reference signal is provided, create one from the input signal
        if reference is None:
            reference = self._create_reference(signal_data)
        
        # Apply the selected filter
        if self.filter_type == 'lms':
            return self._lms_filter(signal_data, reference)
        elif self.filter_type == 'rls':
            return self._rls_filter(signal_data, reference)
        elif self.filter_type == 'kalman':
            return self._kalman_filter(signal_data, reference)
        else:
            raise ValueError(f"Unsupported filter type: {self.filter_type}")
    
    def _adjust_parameters(self, motion_magnitude):
        """Adjust filter parameters based on motion magnitude"""
        # Increase filter length for high motion
        if motion_magnitude > 0.7:  # High motion
            self.filter_length = 20
            self.step_size = 0.05  # Smaller step size for stability
            self.forgetting_factor = 0.95  # Faster adaptation
        else:  # Low motion
            self.filter_length = 10
            self.step_size = 0.1
            self.forgetting_factor = 0.99
    
    def _create_reference(self, signal_data):
        """Create a reference signal from the input signal"""
        # Use a delayed version of the input signal as reference
        delay = 5
        reference = np.zeros_like(signal_data)
        reference[delay:] = signal_data[:-delay]
        return reference
    
    def _lms_filter(self, signal_data, reference):
        """Apply Least Mean Squares (LMS) adaptive filter"""
        # Initialize filter weights
        w = np.zeros(self.filter_length)
        
        # Initialize output signal
        y = np.zeros_like(signal_data)
        
        # Apply LMS algorithm
        for n in range(self.filter_length, len(signal_data)):
            # Extract reference signal window
            x = reference[n-self.filter_length:n][::-1]  # Reverse for convolution
            
            # Calculate filter output
            y[n] = np.dot(w, x)
            
            # Calculate error
            e = signal_data[n] - y[n]
            
            # Update weights
            w = w + self.step_size * e * x
        
        # Return error signal (contains the pulse information)
        return signal_data - y
    
    def _rls_filter(self, signal_data, reference):
        """Apply Recursive Least Squares (RLS) adaptive filter"""
        # Initialize filter weights
        w = np.zeros(self.filter_length)
        
        # Initialize inverse correlation matrix
        P = np.eye(self.filter_length) / 0.01  # Small constant for stability
        
        # Initialize output signal
        y = np.zeros_like(signal_data)
        
        # Apply RLS algorithm
        for n in range(self.filter_length, len(signal_data)):
            # Extract reference signal window
            x = reference[n-self.filter_length:n][::-1]  # Reverse for convolution
            
            # Calculate filter output
            y[n] = np.dot(w, x)
            
            # Calculate error
            e = signal_data[n] - y[n]
            
            # Calculate gain vector
            k = np.dot(P, x) / (self.forgetting_factor + np.dot(np.dot(x, P), x))
            
            # Update weights
            w = w + k * e
            
            # Update inverse correlation matrix
            P = (P - np.outer(k, np.dot(x, P))) / self.forgetting_factor
        
        # Return error signal (contains the pulse information)
        return signal_data - y
    
    def _kalman_filter(self, signal_data, reference):
        """Apply Kalman filter"""
        # State transition model (identity for simplicity)
        A = np.eye(self.filter_length)
        
        # Observation model (use reference signal)
        H = np.zeros((1, self.filter_length))
        
        # Initialize state and covariance
        x = np.zeros(self.filter_length)  # State
        P = np.eye(self.filter_length)  # Covariance
        
        # Process and measurement noise covariances
        Q = self.process_noise * np.eye(self.filter_length)
        R = self.measurement_noise
        
        # Initialize output signal
        y = np.zeros_like(signal_data)
        
        # Apply Kalman filter
        for n in range(self.filter_length, len(signal_data)):
            # Extract reference signal window for observation model
            H[0, :] = reference[n-self.filter_length:n][::-1]  # Reverse for convolution
            
            # Predict
            x = np.dot(A, x)
            P = np.dot(np.dot(A, P), A.T) + Q
            
            # Update
            y[n] = np.dot(H, x)[0]
            e = signal_data[n] - y[n]  # Innovation
            
            S = np.dot(np.dot(H, P), H.T) + R  # Innovation covariance
            K = np.dot(np.dot(P, H.T), np.linalg.inv(S))  # Kalman gain
            
            x = x + np.dot(K, e)  # Update state
            P = P - np.dot(np.dot(K, H), P)  # Update covariance
        
        # Return error signal (contains the pulse information)
        return signal_data - y

def adaptive_filter_with_motion(signal_data, motion_signal, motion_magnitude):
    """Apply adaptive filtering with motion reference
    
    Args:
        signal_data: Input rPPG signal
        motion_signal: Motion reference signal
        motion_magnitude: Motion magnitude for parameter adjustment
        
    Returns:
        Filtered signal
    """
    # Create adaptive filter
    adaptive_filter = AdaptiveFilter()
    
    # Set filter type based on motion magnitude
    if motion_magnitude > 0.7:  # High motion
        adaptive_filter.filter_type = 'rls'  # RLS for high motion
    else:
        adaptive_filter.filter_type = 'lms'  # LMS for low motion
    
    # Apply filtering
    filtered_signal = adaptive_filter.filter(signal_data, motion_signal, motion_magnitude)
    
    return filtered_signal

def create_motion_reference(motion_vectors, signal_length):
    """Create motion reference signal from motion vectors
    
    Args:
        motion_vectors: List of motion vectors for each frame
        signal_length: Length of the signal to create
        
    Returns:
        Motion reference signal
    """
    # Initialize reference signal
    reference = np.zeros(signal_length)
    
    # Fill reference signal with motion magnitudes
    for i, vectors in enumerate(motion_vectors):
        if i < signal_length:
            # Calculate average magnitude of motion vectors
            if vectors:
                avg_magnitude = np.mean([vector['magnitude'] for vector in vectors])
                reference[i] = avg_magnitude
    
    # Normalize reference signal
    if np.max(reference) > 0:
        reference = reference / np.max(reference)
    
    return reference