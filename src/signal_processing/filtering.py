import numpy as np
from scipy import signal
import pywt
import yaml

class SignalFilter:
    """Signal filtering methods for rPPG signals"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['signal_processing']['filtering']
        
        self.filter_type = self.config.get('type', 'bandpass')
        self.static_params = self.config.get('static_params', {})
        self.dynamic_params = self.config.get('dynamic_params', {})
        
        # Default parameters
        self.low_cutoff = self.static_params.get('low_cutoff', 0.5)  # 0.5 Hz = 30 BPM
        self.high_cutoff = self.static_params.get('high_cutoff', 4.0)  # 4.0 Hz = 240 BPM
        self.order = self.static_params.get('order', 3)
        
        # Dynamic parameters
        self.motion_threshold = self.dynamic_params.get('motion_threshold', 0.7)
        self.high_motion_low_cutoff = self.dynamic_params.get('high_motion_low_cutoff', 0.7)  # 0.7 Hz = 42 BPM
        self.high_motion_high_cutoff = self.dynamic_params.get('high_motion_high_cutoff', 2.5)  # 2.5 Hz = 150 BPM
    
    def filter(self, signal_data, fs=30, motion_magnitude=None):
        """Apply filtering to the input signal
        
        Args:
            signal_data: Input signal
            fs: Sampling frequency (Hz)
            motion_magnitude: Optional motion magnitude for dynamic filtering
            
        Returns:
            Filtered signal
        """
        if self.filter_type == 'bandpass':
            return self._bandpass_filter(signal_data, fs)
        elif self.filter_type == 'dynamic_bandpass':
            return self._dynamic_bandpass_filter(signal_data, fs, motion_magnitude)
        elif self.filter_type == 'wavelet':
            return self._wavelet_filter(signal_data)
        else:
            raise ValueError(f"Unsupported filter type: {self.filter_type}")
    
    def _bandpass_filter(self, signal_data, fs):
        """Apply Butterworth bandpass filter"""
        # Normalize cutoff frequencies
        nyq = 0.5 * fs
        low = self.low_cutoff / nyq
        high = self.high_cutoff / nyq
        
        # Design filter
        b, a = signal.butter(self.order, [low, high], btype='band')
        
        # Apply filter
        filtered_signal = signal.filtfilt(b, a, signal_data)
        
        return filtered_signal
    
    def _dynamic_bandpass_filter(self, signal_data, fs, motion_magnitude):
        """Apply dynamic bandpass filter based on motion"""
        # Default to static parameters if motion magnitude is not provided
        if motion_magnitude is None:
            return self._bandpass_filter(signal_data, fs)
        
        # Adjust filter bandwidth based on motion
        if motion_magnitude > self.motion_threshold:
            # Narrow bandwidth for high motion
            low_cutoff = self.high_motion_low_cutoff
            high_cutoff = self.high_motion_high_cutoff
        else:
            # Standard bandwidth for low motion
            low_cutoff = self.low_cutoff
            high_cutoff = self.high_cutoff
        
        # Normalize cutoff frequencies
        nyq = 0.5 * fs
        low = low_cutoff / nyq
        high = high_cutoff / nyq
        
        # Design filter
        b, a = signal.butter(self.order, [low, high], btype='band')
        
        # Apply filter
        filtered_signal = signal.filtfilt(b, a, signal_data)
        
        return filtered_signal
    
    def _wavelet_filter(self, signal_data):
        """Apply wavelet-based filtering"""
        # Wavelet decomposition
        coeffs = pywt.wavedec(signal_data, 'db4', level=4)
        
        # Threshold detail coefficients
        for i in range(1, len(coeffs)):
            # Calculate threshold
            threshold = np.std(coeffs[i]) * 0.5
            
            # Apply soft thresholding
            coeffs[i] = pywt.threshold(coeffs[i], threshold, mode='soft')
        
        # Reconstruct signal
        filtered_signal = pywt.waverec(coeffs, 'db4')
        
        # Trim to original length if needed
        if len(filtered_signal) > len(signal_data):
            filtered_signal = filtered_signal[:len(signal_data)]
        
        return filtered_signal

def detrend_signal(signal_data):
    """Remove trend from signal
    
    Args:
        signal_data: Input signal
        
    Returns:
        Detrended signal
    """
    # Use scipy's detrend function
    detrended_signal = signal.detrend(signal_data)
    
    return detrended_signal

def normalize_signal(signal_data):
    """Normalize signal to zero mean and unit variance
    
    Args:
        signal_data: Input signal
        
    Returns:
        Normalized signal
    """
    # Zero mean
    signal_zeromean = signal_data - np.mean(signal_data)
    
    # Unit variance
    if np.std(signal_zeromean) > 0:
        normalized_signal = signal_zeromean / np.std(signal_zeromean)
    else:
        normalized_signal = signal_zeromean
    
    return normalized_signal

def dynamic_bandpass_filter(signal_data, motion_magnitude, fs=30):
    """Implement dynamic bandpass filter that adjusts parameters based on motion
    
    Args:
        signal_data: Input rPPG signal
        motion_magnitude: Quantified motion magnitude
        fs: Sampling frequency (Hz)
        
    Returns:
        Filtered signal
    """
    # Load configuration
    with open("config/algorithm_config.yaml", 'r') as file:
        config = yaml.safe_load(file)['signal_processing']['filtering']
    
    # Get motion threshold
    MOTION_THRESHOLD = config['dynamic_params'].get('motion_threshold', 0.7)
    
    # Base filter parameters (0.5-4 Hz for heart rate range)
    low_cutoff = 0.5
    high_cutoff = 4.0
    
    # Adjust filter bandwidth based on motion
    if motion_magnitude > MOTION_THRESHOLD:
        # Narrow bandwidth for high motion
        low_cutoff = 0.7
        high_cutoff = 2.5
    
    # Apply Butterworth bandpass filter
    nyq = 0.5 * fs
    low = low_cutoff / nyq
    high = high_cutoff / nyq
    
    b, a = signal.butter(3, [low, high], btype='band')
    filtered_signal = signal.filtfilt(b, a, signal_data)
    
    return filtered_signal

def process_signal(raw_signal, fs=30, motion_magnitude=None):
    """Process raw rPPG signal with filtering and normalization
    
    Args:
        raw_signal: Raw rPPG signal
        fs: Sampling frequency (Hz)
        motion_magnitude: Optional motion magnitude for dynamic filtering
        
    Returns:
        Processed signal
    """
    # Load configuration
    with open("config/algorithm_config.yaml", 'r') as file:
        config = yaml.safe_load(file)['signal_processing']
    
    # Detrending
    if config.get('detrending', True):
        signal_data = detrend_signal(raw_signal)
    else:
        signal_data = raw_signal
    
    # Filtering
    filter_obj = SignalFilter()
    filtered_signal = filter_obj.filter(signal_data, fs, motion_magnitude)
    
    # Normalization
    if config.get('normalization', True):
        processed_signal = normalize_signal(filtered_signal)
    else:
        processed_signal = filtered_signal
    
    return processed_signal