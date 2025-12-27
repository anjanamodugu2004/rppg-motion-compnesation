import cv2
import numpy as np
import os

def read_video(video_path, start_frame=0, num_frames=None):
    """Read frames from a video file
    
    Args:
        video_path: Path to video file
        start_frame: Starting frame index
        num_frames: Number of frames to read (None for all frames)
        
    Returns:
        List of frames
    """
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    # Check if video opened successfully
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Set starting frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    # Determine number of frames to read
    if num_frames is None:
        num_frames = frame_count - start_frame
    
    # Read frames
    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    # Release video file
    cap.release()
    
    return frames, fps

def write_video(frames, output_path, fps=30):
    """Write frames to a video file
    
    Args:
        frames: List of frames
        output_path: Path to output video file
        fps: Frames per second
    """
    if not frames:
        raise ValueError("No frames to write")
    
    # Get frame dimensions
    height, width = frames[0].shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Write frames
    for frame in frames:
        out.write(frame)
    
    # Release video writer
    out.release()

def create_visualization_video(frames, rois, signals, output_path, fps=30):
    """Create visualization video with ROI and signal
    
    Args:
        frames: List of frames
        rois: List of ROI bounding boxes for each frame
        signals: Dictionary of signals for visualization
        output_path: Path to output video file
        fps: Frames per second
    """
    if not frames:
        raise ValueError("No frames to visualize")
    
    # Get frame dimensions
    height, width = frames[0].shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))
    
    # Create visualization frames
    vis_frames = []
    
    # Get signal names and colors
    signal_names = list(signals.keys())
    colors = [
        (0, 255, 0),  # Green
        (0, 0, 255),  # Red
        (255, 0, 0),  # Blue
        (0, 255, 255),  # Yellow
        (255, 0, 255)  # Magenta
    ]
    
    # Ensure we have enough colors
    while len(colors) < len(signal_names):
        colors.append(tuple(np.random.randint(0, 255, 3).tolist()))
    
    # Create signal visualization
    signal_window = 100  # Number of signal points to show
    
    for i, frame in enumerate(frames):
        # Create a copy of the frame
        vis_frame = frame.copy()
        
        # Draw ROI if available
        if i < len(rois) and rois[i] is not None:
            x, y, w, h = rois[i]
            cv2.rectangle(vis_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Create signal visualization
        signal_vis = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        # Draw signal plots
        for j, (name, signal) in enumerate(signals.items()):
            if len(signal) <= i:
                continue
            
            # Get signal window
            start_idx = max(0, i - signal_window)
            end_idx = i + 1
            signal_window_data = signal[start_idx:end_idx]
            
            # Normalize signal to fit in visualization
            if len(signal_window_data) > 1:
                signal_min = min(signal_window_data)
                signal_max = max(signal_window_data)
                signal_range = signal_max - signal_min
                if signal_range > 0:
                    normalized_signal = [int((s - signal_min) / signal_range * (height - 100) + 50) for s in signal_window_data]
                    
                    # Draw signal line
                    for k in range(len(normalized_signal) - 1):
                        pt1 = (int(width * k / len(normalized_signal)), normalized_signal[k])
                        pt2 = (int(width * (k + 1) / len(normalized_signal)), normalized_signal[k + 1])
                        cv2.line(signal_vis, pt1, pt2, colors[j], 2)
            
            # Add signal name
            cv2.putText(signal_vis, name, (10, 30 + j * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[j], 2)
        
        # Add frame number
        cv2.putText(vis_frame, f"Frame: {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Combine frame and signal visualization
        combined = np.hstack((vis_frame, signal_vis))
        vis_frames.append(combined)
        
        # Write frame to video
        out.write(combined)
    
    # Release video writer
    out.release()
    
    return vis_frames

def extract_frames_at_intervals(video_path, output_dir, interval_sec=1):
    """Extract frames from a video at regular intervals
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save extracted frames
        interval_sec: Interval between frames in seconds
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    # Check if video opened successfully
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate frame interval
    frame_interval = int(fps * interval_sec)
    
    # Extract frames
    frame_idx = 0
    while frame_idx < frame_count:
        # Set frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        
        # Read frame
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save frame
        output_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
        cv2.imwrite(output_path, frame)
        
        # Move to next interval
        frame_idx += frame_interval
    
    # Release video file
    cap.release()