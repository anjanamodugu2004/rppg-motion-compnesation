import numpy as np
import pywt
import yaml

class WaveletDenoiser:
    """Wavelet-based denoising for rPPG signals"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Default parameters
        self.wavelet = 'db4'
        self.level = 4
        self.threshold_multiplier = 0.5
        self.mode = 'soft'
    
    def denoise(self, signal_data):
        """Apply wavelet denoising to the input signal
        
        Args:
            signal_data: Input signal
            
        Returns:
            Denoised signal
        """
        # Wavelet decomposition
        coeffs = pywt.wavedec(signal_data, self.wavelet, level=self.level)
        
        # Threshold detail coefficients
        for i in range(1, len(coeffs)):
            # Calculate threshold
            threshold = np.std(coeffs[i]) * self.threshold_multiplier
            
            # Apply thresholding
            coeffs[i] = pywt.threshold(coeffs[i], threshold, mode=self.mode)
        
        # Reconstruct signal
        denoised_signal = pywt.waverec(coeffs, self.wavelet)
        
        # Trim to original length if needed
        if len(denoised_signal) > len(signal_data):
            denoised_signal = denoised_signal[:len(signal_data)]
        
        return denoised_signal

def adaptive_wavelet_denoising(signal_data, motion_magnitude):
    """Apply adaptive wavelet denoising based on motion magnitude
    
    Args:
        signal_data: Input signal
        motion_magnitude: Quantified motion magnitude
        
    Returns:
        Denoised signal
    """
    # Create denoiser
    denoiser = WaveletDenoiser()
    
    # Adjust parameters based on motion magnitude
    if motion_magnitude > 0.7:  # High motion
        denoiser.threshold_multiplier = 0.7  # More aggressive denoising
        denoiser.level = 5  # More decomposition levels
    else:  # Low motion
        denoiser.threshold_multiplier = 0.3  # Less aggressive denoising
        denoiser.level = 3  # Fewer decomposition levels
    
    # Apply denoising
    denoised_signal = denoiser.denoise(signal_data)
    
    return denoised_signal

def multi_resolution_analysis(signal_data, wavelet='db4', max_level=5):
    """Perform multi-resolution analysis of a signal
    
    Args:
        signal_data: Input signal
        wavelet: Wavelet to use
        max_level: Maximum decomposition level
        
    Returns:
        Dictionary of approximation and detail coefficients
    """
    # Determine maximum possible decomposition level
    max_possible_level = pywt.dwt_max_level(len(signal_data), pywt.Wavelet(wavelet).dec_len)
    level = min(max_level, max_possible_level)
    
    # Perform wavelet decomposition
    coeffs = pywt.wavedec(signal_data, wavelet, level=level)
    
    # Extract approximation and detail coefficients
    result = {'approximation': coeffs[0]}
    for i in range(1, len(coeffs)):
        result[f'detail_{i}'] = coeffs[i]
    
    return result

def reconstruct_from_coeffs(coeffs, wavelet='db4'):
    """Reconstruct signal from wavelet coefficients
    
    Args:
        coeffs: Dictionary of approximation and detail coefficients
        wavelet: Wavelet to use
        
    Returns:
        Reconstructed signal
    """
    # Convert dictionary to list of coefficients
    coeff_list = [coeffs['approximation']]
    i = 1
    while f'detail_{i}' in coeffs:
        coeff_list.append(coeffs[f'detail_{i}'])
        i += 1
    
    # Reconstruct signal
    reconstructed_signal = pywt.waverec(coeff_list, wavelet)
    
    return reconstructed_signal

def denoise_signal(signal_data, motion_magnitude=None):
    """Denoise signal using wavelet-based methods
    
    Args:
        signal_data: Input signal
        motion_magnitude: Optional motion magnitude for adaptive denoising
        
    Returns:
        Denoised signal
    """
    if motion_magnitude is not None:
        # Use adaptive denoising
        return adaptive_wavelet_denoising(signal_data, motion_magnitude)
    else:
        # Use standard denoising
        denoiser = WaveletDenoiser()
        return denoiser.denoise(signal_data)