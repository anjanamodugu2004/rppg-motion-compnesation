import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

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

def bandpass_filter(signal_data, fs=30, low_cutoff=0.5, high_cutoff=4.0, order=3):
    """Apply bandpass filter to signal
    
    Args:
        signal_data: Input signal
        fs: Sampling frequency (Hz)
        low_cutoff: Lower cutoff frequency (Hz)
        high_cutoff: Upper cutoff frequency (Hz)
        order: Filter order
        
    Returns:
        Filtered signal
    """
    # Normalize cutoff frequencies
    nyq = 0.5 * fs
    low = low_cutoff / nyq
    high = high_cutoff / nyq
    
    # Design filter
    b, a = signal.butter(order, [low, high], btype='band')
    
    # Apply filter
    filtered_signal = signal.filtfilt(b, a, signal_data)
    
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

def plot_signal(signal_data, fs=30, title="Signal"):
    """Plot signal
    
    Args:
        signal_data: Input signal
        fs: Sampling frequency (Hz)
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    # Create time axis
    time = np.arange(len(signal_data)) / fs
    
    # Create plot
    plt.figure(figsize=(12, 6))
    
    plt.plot(time, signal_data)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(title)
    plt.grid(True)
    
    return plt.gcf()

def plot_spectrum(signal_data, fs=30, title="Frequency Spectrum"):
    """Plot frequency spectrum of a signal
    
    Args:
        signal_data: Input signal
        fs: Sampling frequency (Hz)
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    # Apply Hamming window
    windowed_signal = signal_data * np.hamming(len(signal_data))
    
    # Calculate FFT
    fft = np.fft.rfft(windowed_signal)
    fft_magnitude = np.abs(fft)
    
    # Get frequency bins
    frequencies = np.fft.rfftfreq(len(signal_data), d=1/fs)
    
    # Create plot
    plt.figure(figsize=(12, 6))
    
    plt.plot(frequencies, fft_magnitude)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.title(title)
    
    # Highlight heart rate range (0.5-4.0 Hz, or 30-240 BPM)
    plt.axvspan(0.5, 4.0, alpha=0.2, color='green')
    
    # Add BPM scale on top
    ax1 = plt.gca()
    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax2.set_xticklabels(['30', '60', '90', '120', '150', '180', '210', '240'])
    ax2.set_xlabel('Heart Rate (BPM)')
    
    plt.grid(True)
    
    return plt.gcf()

def segment_signal(signal_data, window_size, overlap=0.5):
    """Segment signal into overlapping windows
    
    Args:
        signal_data: Input signal
        window_size: Window size in samples
        overlap: Overlap ratio (0-1)
        
    Returns:
        List of signal segments
    """
    # Calculate step size
    step_size = int(window_size * (1 - overlap))
    
    # Calculate number of windows
    num_windows = (len(signal_data) - window_size) // step_size + 1
    
    # Extract windows
    windows = []
    for i in range(num_windows):
        start_idx = i * step_size
        end_idx = start_idx + window_size
        windows.append(signal_data[start_idx:end_idx])
    
    return windows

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
    
    # Define signal band (u00b10.1 Hz around the heart rate)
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