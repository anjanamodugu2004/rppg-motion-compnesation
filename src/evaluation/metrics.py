import numpy as np
from scipy import signal
from scipy import stats
import yaml

def calculate_heart_rate(signal_data, fs=30, method='fft'):
    """Calculate heart rate from rPPG signal
    
    Args:
        signal_data: Input rPPG signal
        fs: Sampling frequency (Hz)
        method: Method to use ('fft' or 'peak_detection')
        
    Returns:
        Heart rate in beats per minute (BPM)
    """
    if method == 'fft':
        return _calculate_hr_fft(signal_data, fs)
    elif method == 'peak_detection':
        return _calculate_hr_peak_detection(signal_data, fs)
    else:
        raise ValueError(f"Unsupported heart rate calculation method: {method}")

def _calculate_hr_fft(signal_data, fs):
    """Calculate heart rate using FFT"""
    # Apply Hamming window
    windowed_signal = signal_data * np.hamming(len(signal_data))
    
    # Calculate FFT
    fft = np.fft.rfft(windowed_signal)
    fft_magnitude = np.abs(fft)
    
    # Get frequency bins
    frequencies = np.fft.rfftfreq(len(signal_data), d=1/fs)
    
    # Define heart rate range (0.5-4.0 Hz, or 30-240 BPM)
    min_freq = 0.5
    max_freq = 4.0
    
    # Find indices for the frequency range of interest
    idx_min = np.argmin(np.abs(frequencies - min_freq))
    idx_max = np.argmin(np.abs(frequencies - max_freq))
    
    # Find the frequency with maximum power in the range of interest
    idx_max_power = idx_min + np.argmax(fft_magnitude[idx_min:idx_max+1])
    freq_max_power = frequencies[idx_max_power]
    
    # Convert frequency to BPM
    hr = freq_max_power * 60
    
    return hr

def _calculate_hr_peak_detection(signal_data, fs):
    """Calculate heart rate using peak detection"""
    # Find peaks
    peaks, _ = signal.find_peaks(signal_data, distance=fs//4)  # Minimum distance between peaks
    
    if len(peaks) < 2:
        # Not enough peaks detected
        return 0
    
    # Calculate intervals between peaks
    intervals = np.diff(peaks) / fs  # in seconds
    
    # Calculate average interval
    avg_interval = np.mean(intervals)
    
    # Convert to BPM
    hr = 60 / avg_interval
    
    return hr

def calculate_snr(signal_data, fs=30, hr=None):
    """Calculate signal-to-noise ratio
    
    Args:
        signal_data: Input rPPG signal
        fs: Sampling frequency (Hz)
        hr: Optional heart rate (BPM) to define the signal band
        
    Returns:
        Signal-to-noise ratio in dB
    """
    # Calculate FFT
    fft = np.fft.rfft(signal_data)
    fft_magnitude = np.abs(fft)**2
    
    # Get frequency bins
    frequencies = np.fft.rfftfreq(len(signal_data), d=1/fs)
    
    # Define heart rate range
    if hr is None:
        hr = _calculate_hr_fft(signal_data, fs)
    
    # Convert HR from BPM to Hz
    hr_hz = hr / 60
    
    # Define signal band (±0.1 Hz around the heart rate)
    signal_band_min = max(0.5, hr_hz - 0.1)
    signal_band_max = min(4.0, hr_hz + 0.1)
    
    # Find indices for the signal band
    idx_signal_min = np.argmin(np.abs(frequencies - signal_band_min))
    idx_signal_max = np.argmin(np.abs(frequencies - signal_band_max))
    
    # Calculate power in the signal band
    signal_power = np.sum(fft_magnitude[idx_signal_min:idx_signal_max+1])
    
    # Define noise bands (0.5-4.0 Hz excluding the signal band)
    idx_min = np.argmin(np.abs(frequencies - 0.5))
    idx_max = np.argmin(np.abs(frequencies - 4.0))
    
    # Calculate power in the noise bands
    noise_power = np.sum(fft_magnitude[idx_min:idx_signal_min]) + np.sum(fft_magnitude[idx_signal_max+1:idx_max+1])
    
    # Calculate SNR
    if noise_power > 0:
        snr = 10 * np.log10(signal_power / noise_power)
    else:
        snr = 0
    
    return snr

def calculate_mae(predicted, ground_truth):
    """Calculate Mean Absolute Error
    
    Args:
        predicted: Predicted values
        ground_truth: Ground truth values
        
    Returns:
        Mean Absolute Error
    """
    return np.mean(np.abs(predicted - ground_truth))

def calculate_rmse(predicted, ground_truth):
    """Calculate Root Mean Squared Error
    
    Args:
        predicted: Predicted values
        ground_truth: Ground truth values
        
    Returns:
        Root Mean Squared Error
    """
    return np.sqrt(np.mean((predicted - ground_truth)**2))

def calculate_pearson(predicted, ground_truth):
    """Calculate Pearson correlation coefficient
    
    Args:
        predicted: Predicted values
        ground_truth: Ground truth values
        
    Returns:
        Pearson correlation coefficient
    """
    return stats.pearsonr(predicted, ground_truth)[0]

def calculate_bpm_error(predicted_hr, ground_truth_hr):
    """Calculate heart rate error in BPM
    
    Args:
        predicted_hr: Predicted heart rate (BPM)
        ground_truth_hr: Ground truth heart rate (BPM)
        
    Returns:
        Heart rate error in BPM
    """
    return np.abs(predicted_hr - ground_truth_hr)

def evaluate_rppg(predicted_signal, ground_truth_signal, fs=30):
    """Evaluate rPPG signal against ground truth
    
    Args:
        predicted_signal: Predicted rPPG signal
        ground_truth_signal: Ground truth PPG signal
        fs: Sampling frequency (Hz)
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Load configuration
    with open("config/algorithm_config.yaml", 'r') as file:
        config = yaml.safe_load(file)['evaluation']
    
    metrics = config.get('metrics', ['mae', 'rmse', 'pearson', 'snr', 'bpm_error'])
    results = {}
    
    # Calculate heart rates
    predicted_hr = calculate_heart_rate(predicted_signal, fs)
    ground_truth_hr = calculate_heart_rate(ground_truth_signal, fs)
    
    # Calculate metrics
    if 'mae' in metrics:
        results['mae'] = calculate_mae(predicted_signal, ground_truth_signal)
    
    if 'rmse' in metrics:
        results['rmse'] = calculate_rmse(predicted_signal, ground_truth_signal)
    
    if 'pearson' in metrics:
        results['pearson'] = calculate_pearson(predicted_signal, ground_truth_signal)
    
    if 'snr' in metrics:
        results['snr'] = calculate_snr(predicted_signal, fs, predicted_hr)
    
    if 'bpm_error' in metrics:
        results['bpm_error'] = calculate_bpm_error(predicted_hr, ground_truth_hr)
    
    # Add heart rates
    results['predicted_hr'] = predicted_hr
    results['ground_truth_hr'] = ground_truth_hr
    
    return results

def evaluate_with_windows(predicted_signal, ground_truth_signal, fs=30, window_size=10, overlap=0.5):
    """Evaluate rPPG signal using sliding windows
    
    Args:
        predicted_signal: Predicted rPPG signal
        ground_truth_signal: Ground truth PPG signal
        fs: Sampling frequency (Hz)
        window_size: Window size in seconds
        overlap: Window overlap ratio (0-1)
        
    Returns:
        List of evaluation metrics for each window
    """
    # Convert window size from seconds to samples
    window_samples = int(window_size * fs)
    
    # Calculate step size based on overlap
    step_samples = int(window_samples * (1 - overlap))
    
    # Ensure signals have the same length
    min_length = min(len(predicted_signal), len(ground_truth_signal))
    predicted_signal = predicted_signal[:min_length]
    ground_truth_signal = ground_truth_signal[:min_length]
    
    # Calculate number of windows
    num_windows = (min_length - window_samples) // step_samples + 1
    
    # Initialize results list
    results = []
    
    # Process each window
    for i in range(num_windows):
        start_idx = i * step_samples
        end_idx = start_idx + window_samples
        
        # Extract window
        pred_window = predicted_signal[start_idx:end_idx]
        gt_window = ground_truth_signal[start_idx:end_idx]
        
        # Evaluate window
        window_results = evaluate_rppg(pred_window, gt_window, fs)
        window_results['window_start'] = start_idx / fs  # in seconds
        window_results['window_end'] = end_idx / fs  # in seconds
        
        results.append(window_results)
    
    return results