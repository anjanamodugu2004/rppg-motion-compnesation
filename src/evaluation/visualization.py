import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import cv2

def plot_signals(signals, labels, fs=30, title="Signal Comparison"):
    """Plot multiple signals for comparison
    
    Args:
        signals: List of signals to plot
        labels: List of labels for each signal
        fs: Sampling frequency (Hz)
        title: Plot title
    """
    # Create time axis
    max_length = max(len(signal) for signal in signals)
    time = np.arange(max_length) / fs
    
    # Create plot
    plt.figure(figsize=(12, 6))
    
    for i, (signal, label) in enumerate(zip(signals, labels)):
        plt.plot(time[:len(signal)], signal, label=label)
    
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    return plt.gcf()

def plot_spectrum(signal, fs=30, title="Frequency Spectrum"):
    """Plot frequency spectrum of a signal
    
    Args:
        signal: Input signal
        fs: Sampling frequency (Hz)
        title: Plot title
    """
    # Apply Hamming window
    windowed_signal = signal * np.hamming(len(signal))
    
    # Calculate FFT
    fft = np.fft.rfft(windowed_signal)
    fft_magnitude = np.abs(fft)
    
    # Get frequency bins
    frequencies = np.fft.rfftfreq(len(signal), d=1/fs)
    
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

def plot_heart_rate_comparison(predicted_hr, ground_truth_hr, times=None, title="Heart Rate Comparison"):
    """Plot heart rate comparison
    
    Args:
        predicted_hr: Predicted heart rate values
        ground_truth_hr: Ground truth heart rate values
        times: Optional time points for each heart rate value
        title: Plot title
    """
    # Create time axis if not provided
    if times is None:
        times = np.arange(len(predicted_hr))
    
    # Create plot
    plt.figure(figsize=(12, 6))
    
    plt.plot(times, predicted_hr, 'r-', label='Predicted HR')
    plt.plot(times, ground_truth_hr, 'b-', label='Ground Truth HR')
    
    plt.xlabel('Time (s)')
    plt.ylabel('Heart Rate (BPM)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    # Calculate error metrics
    mae = np.mean(np.abs(predicted_hr - ground_truth_hr))
    rmse = np.sqrt(np.mean((predicted_hr - ground_truth_hr)**2))
    
    # Add error metrics to plot
    plt.figtext(0.15, 0.85, f'MAE: {mae:.2f} BPM\nRMSE: {rmse:.2f} BPM', 
                bbox=dict(facecolor='white', alpha=0.8))
    
    return plt.gcf()

def plot_bland_altman(predicted_hr, ground_truth_hr, title="Bland-Altman Plot"):
    """Create Bland-Altman plot for heart rate agreement
    
    Args:
        predicted_hr: Predicted heart rate values
        ground_truth_hr: Ground truth heart rate values
        title: Plot title
    """
    # Calculate differences and means
    differences = predicted_hr - ground_truth_hr
    means = (predicted_hr + ground_truth_hr) / 2
    
    # Calculate mean difference and limits of agreement
    mean_diff = np.mean(differences)
    std_diff = np.std(differences)
    upper_limit = mean_diff + 1.96 * std_diff
    lower_limit = mean_diff - 1.96 * std_diff
    
    # Create plot
    plt.figure(figsize=(10, 8))
    
    plt.scatter(means, differences, alpha=0.7)
    plt.axhline(mean_diff, color='k', linestyle='-', label='Mean difference')
    plt.axhline(upper_limit, color='r', linestyle='--', label='Upper limit of agreement')
    plt.axhline(lower_limit, color='r', linestyle='--', label='Lower limit of agreement')
    
    plt.xlabel('Mean of Predicted and Ground Truth HR (BPM)')
    plt.ylabel('Difference (Predicted - Ground Truth) (BPM)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    # Add statistics to plot
    plt.figtext(0.15, 0.85, 
                f'Mean difference: {mean_diff:.2f} BPM\n'
                f'SD of differences: {std_diff:.2f} BPM\n'
                f'95% limits of agreement: ({lower_limit:.2f}, {upper_limit:.2f}) BPM', 
                bbox=dict(facecolor='white', alpha=0.8))
    
    return plt.gcf()

def visualize_roi(frame, roi, landmarks=None, motion_vectors=None):
    """Visualize ROI, landmarks, and motion vectors on a frame
    
    Args:
        frame: Input video frame
        roi: ROI bounding box as (x, y, width, height)
        landmarks: Optional facial landmarks as list of (x, y) coordinates
        motion_vectors: Optional motion vectors
        
    Returns:
        Visualization frame
    """
    # Create a copy of the frame
    vis_frame = frame.copy()
    
    # Draw ROI
    if roi is not None:
        x, y, w, h = roi
        cv2.rectangle(vis_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Draw landmarks
    if landmarks is not None:
        for x, y in landmarks:
            cv2.circle(vis_frame, (int(x), int(y)), 2, (0, 0, 255), -1)
    
    # Draw motion vectors
    if motion_vectors is not None:
        for vector in motion_vectors:
            start_point = tuple(map(int, vector['start_point']))
            end_point = tuple(map(int, vector['end_point']))
            cv2.arrowedLine(vis_frame, start_point, end_point, (255, 0, 0), 1)
    
    return vis_frame

def create_heatmap(frame, signal_quality, roi=None):
    """Create a heatmap overlay showing signal quality
    
    Args:
        frame: Input video frame
        signal_quality: 2D array of signal quality values (0-1)
        roi: Optional ROI to focus on
        
    Returns:
        Frame with heatmap overlay
    """
    # Create a copy of the frame
    vis_frame = frame.copy()
    
    # Resize signal quality to match frame size if needed
    if signal_quality.shape != frame.shape[:2]:
        signal_quality = cv2.resize(signal_quality, (frame.shape[1], frame.shape[0]))
    
    # Create colormap (blue to red, where red is high quality)
    cmap = LinearSegmentedColormap.from_list('rppg_cmap', ['blue', 'green', 'red'])
    
    # Apply colormap
    heatmap = (cmap(signal_quality) * 255).astype(np.uint8)
    
    # Convert to BGR for OpenCV
    heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGBA2BGR)
    
    # Create mask for ROI if provided
    if roi is not None:
        x, y, w, h = roi
        mask = np.zeros_like(frame[:, :, 0])
        mask[y:y+h, x:x+w] = 1
        
        # Apply mask
        for c in range(3):
            heatmap_bgr[:, :, c] = heatmap_bgr[:, :, c] * mask
    
    # Blend with original frame
    alpha = 0.5
    vis_frame = cv2.addWeighted(vis_frame, 1 - alpha, heatmap_bgr, alpha, 0)
    
    return vis_frame

def create_dashboard(frame, roi, rppg_signal, hr, snr, motion_magnitude):
    """Create a dashboard visualization
    
    Args:
        frame: Current video frame
        roi: ROI bounding box
        rppg_signal: Recent rPPG signal values
        hr: Current heart rate (BPM)
        snr: Current signal-to-noise ratio (dB)
        motion_magnitude: Current motion magnitude
        
    Returns:
        Dashboard visualization frame
    """
    # Create a larger canvas
    h, w = frame.shape[:2]
    dashboard = np.zeros((h, w * 2, 3), dtype=np.uint8)
    
    # Draw ROI on frame
    vis_frame = visualize_roi(frame, roi)
    
    # Add frame to dashboard
    dashboard[:h, :w] = vis_frame
    
    # Create signal plot
    fig = plt.figure(figsize=(8, 6), dpi=100)
    plt.plot(rppg_signal, 'g-')
    plt.title('rPPG Signal')
    plt.xlabel('Samples')
    plt.ylabel('Amplitude')
    plt.grid(True)
    
    # Convert plot to image
    fig.canvas.draw()
    plot_img = np.array(fig.canvas.renderer.buffer_rgba())
    plt.close(fig)
    
    # Convert RGBA to BGR
    plot_img = cv2.cvtColor(plot_img, cv2.COLOR_RGBA2BGR)
    
    # Resize plot to fit dashboard
    plot_img = cv2.resize(plot_img, (w, h // 2))
    
    # Add plot to dashboard
    dashboard[:h//2, w:] = plot_img
    
    # Create info panel
    info_panel = np.zeros((h // 2, w, 3), dtype=np.uint8)
    
    # Add text information
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(info_panel, f"Heart Rate: {hr:.1f} BPM", (20, 40), font, 1, (0, 255, 0), 2)
    cv2.putText(info_panel, f"SNR: {snr:.1f} dB", (20, 90), font, 1, (0, 255, 0), 2)
    
    # Add motion indicator
    motion_text = "Motion: "
    cv2.putText(info_panel, motion_text, (20, 140), font, 1, (0, 255, 0), 2)
    
    # Draw motion bar
    bar_x = 20 + len(motion_text) * 20
    bar_y = 130
    bar_width = 200
    bar_height = 20
    
    # Draw background bar
    cv2.rectangle(info_panel, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
    
    # Draw filled bar based on motion magnitude (normalized to 0-1)
    motion_norm = min(1.0, motion_magnitude / 2.0)  # Normalize to 0-1, capping at 1.0
    filled_width = int(bar_width * motion_norm)
    
    # Color changes from green (low motion) to red (high motion)
    color = (0, 255 * (1 - motion_norm), 255 * motion_norm)
    cv2.rectangle(info_panel, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), color, -1)
    
    # Add info panel to dashboard
    dashboard[h//2:, w:] = info_panel
    
    return dashboard