import numpy as np
import cv2
import yaml

from src.preprocessing.face_detection import detect_face
from src.preprocessing.roi_extraction import extract_landmarks, define_facial_rois
from src.preprocessing.motion_quantification import calculate_stability
from src.tracking.adaptive_roi import adaptive_roi_tracking, predict_roi_from_motion
from src.signal_processing.filtering import dynamic_bandpass_filter
from src.methods.adaptive_filtering import adaptive_filter_with_motion, create_motion_reference

def weighted_signal_averaging(roi_signals, motion_stability):
    """Combine signals from multiple ROIs weighted by their motion stability
    
    Args:
        roi_signals: Dictionary of signals from different ROIs
        motion_stability: Stability score for each ROI
        
    Returns:
        Combined weighted signal
    """
    # Normalize stability scores
    total_stability = sum(motion_stability.values())
    normalized_weights = {roi: score/total_stability 
                         for roi, score in motion_stability.items()}
    
    # Initialize combined signal
    combined_signal = np.zeros_like(list(roi_signals.values())[0])
    
    # Weighted combination
    for roi, signal in roi_signals.items():
        weight = normalized_weights[roi]
        combined_signal += signal * weight
    
    return combined_signal

class MotionCompensatedRPPG:
    """Motion-compensated rPPG extraction"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['motion_compensation']
        
        self.enabled = self.config.get('enabled', True)
        self.roi_weighting = self.config.get('roi_weighting', True)
        self.adaptive_filtering = self.config.get('adaptive_filtering', True)
        self.signal_fusion = self.config.get('signal_fusion', 'weighted_average')
    
    def extract_signal(self, frames):
        """Extract rPPG signal with motion compensation
        
        Args:
            frames: List of video frames
            
        Returns:
            Extracted rPPG signal
        """
        if not self.enabled or len(frames) < 2:
            # Fall back to baseline method if motion compensation is disabled
            from src.methods.baseline_methods import run_baseline_method
            return run_baseline_method(frames, [None] * len(frames), 'green')
        
        # Initialize variables
        rois = [None] * len(frames)
        motion_vectors_list = []
        motion_magnitudes = []
        
        # Step 1: Detect face in the first frame
        face_rect = detect_face(frames[0])
        if face_rect is None:
            # Fall back to baseline method if face detection fails
            from src.methods.baseline_methods import run_baseline_method
            return run_baseline_method(frames, [None] * len(frames), 'green')
        
        rois[0] = face_rect
        prev_roi = face_rect
        
        # Step 2: Track ROI and quantify motion for each frame
        from src.preprocessing.motion_quantification import MotionQuantifier
        motion_quantifier = MotionQuantifier()
        
        for i in range(1, len(frames)):
            # Quantify motion between consecutive frames
            motion_vectors, motion_magnitude = motion_quantifier.quantify(
                frames[i-1], frames[i], prev_roi)
            
            motion_vectors_list.append(motion_vectors)
            motion_magnitudes.append(motion_magnitude)
            
            # Track ROI with motion compensation
            current_roi = adaptive_roi_tracking(frames[i], prev_roi, motion_vectors)
            rois[i] = current_roi
            prev_roi = current_roi
        
        # Step 3: Extract signals from each ROI
        roi_signals = {}
        
        # Extract landmarks and define multiple ROIs for each frame
        for i, frame in enumerate(frames):
            if rois[i] is None:
                continue
            
            landmarks = extract_landmarks(frame, rois[i])
            if landmarks is None:
                continue
            
            # Define multiple ROIs (forehead, cheeks, glabella)
            frame_rois = define_facial_rois(landmarks)
            if not frame_rois:
                continue
            
            # Initialize ROI signals if not already done
            for roi_name in frame_rois.keys():
                if roi_name not in roi_signals:
                    roi_signals[roi_name] = []
            
            # Extract raw signal from each ROI
            for roi_name, roi_bbox in frame_rois.items():
                # Extract ROI
                x, y, w, h = roi_bbox
                roi_pixels = frame[y:y+h, x:x+w]
                
                # Apply skin segmentation
                from src.preprocessing.skin_segmentation import SkinSegmenter
                segmenter = SkinSegmenter()
                mask = segmenter.segment(roi_pixels)
                
                # Calculate average green channel value (only from skin pixels)
                if np.sum(mask) > 0:  # Check if any skin pixels were detected
                    g = roi_pixels[:, :, 1]
                    g_avg = np.sum(g * mask) / np.sum(mask)
                    roi_signals[roi_name].append(g_avg)
                else:
                    # No skin pixels detected, use average of whole ROI
                    g = roi_pixels[:, :, 1]
                    g_avg = np.mean(g)
                    roi_signals[roi_name].append(g_avg)
        
        # Step 4: Calculate stability scores for each ROI
        stability_scores = {}
        
        for roi_name, signal in roi_signals.items():
            if len(signal) < len(frames) // 2:  # Skip ROIs with too few samples
                continue
            
            # Convert to numpy array and pad if necessary
            signal_array = np.array(signal)
            if len(signal_array) < len(frames):
                pad_length = len(frames) - len(signal_array)
                signal_array = np.pad(signal_array, (0, pad_length), 'edge')
            
            # Calculate signal quality (inverse of variance)
            from scipy import signal as sp_signal
            # Detrend the signal
            detrended = sp_signal.detrend(signal_array)
            # Calculate variance in a sliding window
            window_size = min(30, len(detrended) // 3)
            variances = [np.var(detrended[i:i+window_size]) 
                         for i in range(len(detrended) - window_size)]
            avg_variance = np.mean(variances) if variances else np.var(detrended)
            
            # Higher stability for lower variance
            stability = 1.0 / (1.0 + avg_variance)
            stability_scores[roi_name] = stability
            
            # Store the processed signal
            roi_signals[roi_name] = signal_array
        
        # Step 5: Combine signals based on stability
        if not stability_scores:  # No valid ROIs
            # Fall back to baseline method
            from src.methods.baseline_methods import run_baseline_method
            return run_baseline_method(frames, rois, 'green')
        
        if self.roi_weighting and len(stability_scores) > 1:
            # Weighted combination of ROI signals
            combined_signal = weighted_signal_averaging(roi_signals, stability_scores)
        else:
            # Use the most stable ROI
            best_roi = max(stability_scores.items(), key=lambda x: x[1])[0]
            combined_signal = roi_signals[best_roi]
        
        # Step 6: Apply adaptive filtering if enabled
        if self.adaptive_filtering and motion_magnitudes:
            # Calculate average motion magnitude
            avg_motion = np.mean(motion_magnitudes)
            
            # Create motion reference signal
            motion_reference = create_motion_reference(motion_vectors_list, len(combined_signal))
            
            # Apply adaptive filtering
            filtered_signal = adaptive_filter_with_motion(
                combined_signal, motion_reference, avg_motion)
        else:
            # Apply standard bandpass filtering
            avg_motion = np.mean(motion_magnitudes) if motion_magnitudes else 0
            filtered_signal = dynamic_bandpass_filter(combined_signal, avg_motion)
        
        return filtered_signal

def extract_rppg_with_motion_compensation(video_path, start_frame=0, num_frames=300):
    """Extract rPPG signal from video with motion compensation
    
    Args:
        video_path: Path to video file
        start_frame: Starting frame index
        num_frames: Number of frames to process
        
    Returns:
        Extracted rPPG signal
    """
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    # Check if video opened successfully
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None
    
    # Set starting frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    # Read frames
    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    # Release video file
    cap.release()
    
    # Check if enough frames were read
    if len(frames) < 2:
        print(f"Error: Not enough frames in video {video_path}")
        return None
    
    # Extract rPPG signal with motion compensation
    rppg = MotionCompensatedRPPG()
    signal = rppg.extract_signal(frames)
    
    return signal

def compare_methods_with_motion(video_path, start_frame=0, num_frames=300):
    """Compare different rPPG methods with and without motion compensation
    
    Args:
        video_path: Path to video file
        start_frame: Starting frame index
        num_frames: Number of frames to process
        
    Returns:
        Dictionary of extracted signals
    """
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    # Check if video opened successfully
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None
    
    # Set starting frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    # Read frames
    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    # Release video file
    cap.release()
    
    # Check if enough frames were read
    if len(frames) < 2:
        print(f"Error: Not enough frames in video {video_path}")
        return None
    
    # Initialize results dictionary
    results = {}
    
    # Run baseline methods
    from src.methods.baseline_methods import run_baseline_method
    
    # Detect ROIs for baseline methods
    rois = [None] * len(frames)
    face_rect = detect_face(frames[0])
    if face_rect is not None:
        rois[0] = face_rect
        prev_roi = face_rect
        
        # Simple tracking for remaining frames
        for i in range(1, len(frames)):
            face_rect = detect_face(frames[i])
            if face_rect is not None:
                rois[i] = face_rect
                prev_roi = face_rect
            else:
                # Use previous ROI if face detection fails
                rois[i] = prev_roi
    
    # Run baseline methods
    baseline_methods = ['green', 'chrom', 'pos', 'pbv', 'ica']
    for method in baseline_methods:
        results[method] = run_baseline_method(frames, rois, method)
    
    # Run motion-compensated method
    rppg = MotionCompensatedRPPG()
    results['motion_compensated'] = rppg.extract_signal(frames)
    
    return results