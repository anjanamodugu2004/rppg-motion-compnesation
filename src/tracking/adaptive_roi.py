import cv2
import numpy as np
import yaml

from src.preprocessing.face_detection import detect_face
from src.preprocessing.roi_extraction import extract_landmarks, define_facial_rois
from src.preprocessing.motion_quantification import calculate_stability, select_roi_by_stability
from src.tracking.klt_tracker import track_roi_with_klt
from src.tracking.deep_tracker import track_roi_with_deep_tracker

def predict_roi_from_motion(prev_roi, motion_vectors):
    """Predict ROI position based on motion vectors
    
    Args:
        prev_roi: Previous ROI bounding box as (x, y, width, height)
        motion_vectors: List of motion vectors
        
    Returns:
        Predicted ROI bounding box
    """
    if not motion_vectors:
        return prev_roi
    
    # Calculate average displacement from motion vectors
    dx_sum = 0
    dy_sum = 0
    count = 0
    
    for vector in motion_vectors:
        dx, dy = vector['displacement']
        dx_sum += dx
        dy_sum += dy
        count += 1
    
    if count > 0:
        avg_dx = dx_sum / count
        avg_dy = dy_sum / count
    else:
        avg_dx = 0
        avg_dy = 0
    
    # Update ROI position
    x, y, w, h = prev_roi
    new_x = int(x + avg_dx)
    new_y = int(y + avg_dy)
    
    # Ensure the ROI stays within reasonable bounds
    # (assuming a typical frame size, this would be adjusted in practice)
    new_x = max(0, min(new_x, 1920 - w))
    new_y = max(0, min(new_y, 1080 - h))
    
    return (new_x, new_y, w, h)

def adaptive_roi_tracking(frame, prev_roi, motion_vectors):
    """Track ROI with motion compensation based on detected motion vectors
    
    Args:
        frame: Current video frame
        prev_roi: Previously detected ROI
        motion_vectors: Calculated motion vectors
        
    Returns:
        Updated ROI with motion compensation
    """
    # Face detection and tracking
    face_rect = detect_face(frame)
    
    # If face detection fails, use motion vectors to predict ROI
    if face_rect is None:
        predicted_roi = predict_roi_from_motion(prev_roi, motion_vectors)
        return predicted_roi
    
    # Extract facial landmarks
    landmarks = extract_landmarks(frame, face_rect)
    
    if landmarks is None:
        # If landmark detection fails, fall back to simple tracking
        return track_roi_with_klt(frame, frame, prev_roi)
    
    # Define multiple ROIs (forehead, cheeks, glabella)
    rois = define_facial_rois(landmarks)
    
    if not rois:
        # If ROI definition fails, use the face rectangle
        return face_rect
    
    # Calculate stability score for each ROI based on motion
    stability_scores = calculate_stability(rois, motion_vectors)
    
    # Select most stable ROIs or weight them by stability
    selected_roi = select_roi_by_stability(rois, stability_scores)
    
    return selected_roi

def get_adaptive_roi(prev_frame, curr_frame, prev_roi=None, deep_tracker=None):
    """Get adaptive ROI using the best available method
    
    Args:
        prev_frame: Previous video frame
        curr_frame: Current video frame
        prev_roi: Previously detected ROI (optional)
        deep_tracker: Deep tracker instance (optional)
        
    Returns:
        Updated ROI and deep tracker instance
    """
    # Load configuration
    with open("config/algorithm_config.yaml", 'r') as file:
        config = yaml.safe_load(file)['tracking']
    
    method = config.get('method', 'adaptive_roi')
    
    # If no previous ROI, detect face
    if prev_roi is None:
        face_rect = detect_face(curr_frame)
        if face_rect is None:
            # No face detected, return None
            return None, deep_tracker
        prev_roi = face_rect
    
    # Calculate motion vectors
    from src.preprocessing.motion_quantification import MotionQuantifier
    motion_quantifier = MotionQuantifier()
    motion_vectors, _ = motion_quantifier.quantify(prev_frame, curr_frame)
    
    # Use the selected tracking method
    if method == 'klt':
        new_roi = track_roi_with_klt(prev_frame, curr_frame, prev_roi)
        return new_roi, deep_tracker
    elif method == 'deep':
        new_roi, updated_tracker = track_roi_with_deep_tracker(prev_frame, curr_frame, prev_roi, deep_tracker)
        return new_roi, updated_tracker
    elif method == 'adaptive_roi':
        new_roi = adaptive_roi_tracking(curr_frame, prev_roi, motion_vectors)
        return new_roi, deep_tracker
    else:
        # Default to face detection
        face_rect = detect_face(curr_frame)
        if face_rect is not None:
            return face_rect, deep_tracker
        else:
            return prev_roi, deep_tracker