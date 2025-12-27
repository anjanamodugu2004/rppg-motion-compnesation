import numpy as np
from sklearn.decomposition import FastICA, PCA
import yaml

class BlindSourceSeparation:
    """Blind source separation methods for rPPG signal extraction"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['signal_processing']
        
        self.method = 'ica'  # Default method
    
    def separate(self, signals):
        """Apply blind source separation to extract rPPG signal
        
        Args:
            signals: Multi-channel input signals (e.g., RGB channels)
            
        Returns:
            Separated source signals
        """
        if self.method == 'ica':
            return self._apply_ica(signals)
        elif self.method == 'pca':
            return self._apply_pca(signals)
        else:
            raise ValueError(f"Unsupported BSS method: {self.method}")
    
    def _apply_ica(self, signals):
        """Apply Independent Component Analysis"""
        # Transpose to have shape (n_samples, n_features)
        X = signals.T
        
        # Apply FastICA
        ica = FastICA(n_components=X.shape[1], random_state=42)
        S = ica.fit_transform(X)
        
        # Transpose back to original shape
        sources = S.T
        
        return sources
    
    def _apply_pca(self, signals):
        """Apply Principal Component Analysis"""
        # Transpose to have shape (n_samples, n_features)
        X = signals.T
        
        # Apply PCA
        pca = PCA(n_components=X.shape[1])
        S = pca.fit_transform(X)
        
        # Transpose back to original shape
        sources = S.T
        
        return sources

def select_pulse_component(sources, fs=30):
    """Select the component most likely to be the pulse signal
    
    Args:
        sources: Separated source signals
        fs: Sampling frequency (Hz)
        
    Returns:
        Selected pulse signal
    """
    # Define expected heart rate range
    min_hr = 0.5  # Hz (30 BPM)
    max_hr = 4.0  # Hz (240 BPM)
    
    # Calculate power spectrum for each source
    best_source = None
    best_snr = -float('inf')
    
    for i, source in enumerate(sources):
        # Calculate power spectrum
        f, pxx = get_power_spectrum(source, fs)
        
        # Calculate SNR in the heart rate range
        snr = calculate_snr(f, pxx, min_hr, max_hr)
        
        if snr > best_snr:
            best_snr = snr
            best_source = source
    
    return best_source

def get_power_spectrum(signal_data, fs):
    """Calculate power spectrum of a signal
    
    Args:
        signal_data: Input signal
        fs: Sampling frequency (Hz)
        
    Returns:
        Frequencies and power spectrum
    """
    # Calculate power spectrum using Welch's method
    f, pxx = np.fft.rfftfreq(len(signal_data), d=1/fs), np.abs(np.fft.rfft(signal_data))**2
    
    return f, pxx

def calculate_snr(f, pxx, min_freq, max_freq):
    """Calculate signal-to-noise ratio in a frequency range
    
    Args:
        f: Frequencies
        pxx: Power spectrum
        min_freq: Minimum frequency of interest (Hz)
        max_freq: Maximum frequency of interest (Hz)
        
    Returns:
        Signal-to-noise ratio
    """
    # Find indices for the frequency range of interest
    idx_min = np.argmin(np.abs(f - min_freq))
    idx_max = np.argmin(np.abs(f - max_freq))
    
    # Calculate power in the frequency range of interest
    signal_power = np.sum(pxx[idx_min:idx_max+1])
    
    # Calculate power outside the frequency range of interest
    noise_power = np.sum(pxx[:idx_min]) + np.sum(pxx[idx_max+1:])
    
    # Calculate SNR
    if noise_power > 0:
        snr = 10 * np.log10(signal_power / noise_power)
    else:
        snr = 0
    
    return snr

def apply_bss(raw_signals, method='ica'):
    """Apply blind source separation to extract rPPG signal
    
    Args:
        raw_signals: Raw multi-channel signals (e.g., RGB channels)
        method: BSS method to use ('ica' or 'pca')
        
    Returns:
        Extracted pulse signal
    """
    # Check if we have enough samples
    if len(raw_signals) < 10:
        # Not enough samples for BSS, return green channel
        return raw_signals[:, 1]
    
    # Apply BSS
    bss = BlindSourceSeparation()
    bss.method = method
    sources = bss.separate(raw_signals)
    
    # Select the pulse component
    pulse_signal = select_pulse_component(sources)
    
    return pulse_signal