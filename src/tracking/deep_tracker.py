import cv2
import numpy as np
import yaml
import os

class DeepTracker:
    """Deep learning-based object tracker"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['tracking']['deep_tracker']
        
        self.model = self.config.get('model', 'siamrpn')
        self.update_interval = self.config.get('update_interval', 5)
        
        # Initialize tracker based on model type
        self.tracker = self._create_tracker()
        
        # Initialize state variables
        self.frame_count = 0
        self.initialized = False
    
    def _create_tracker(self):
        """Create the appropriate tracker based on configuration"""
        if self.model == 'siamrpn':
            # Use OpenCV's TrackerCSRT as a substitute for SiamRPN
            # In a real implementation, you would load the SiamRPN model here
            return cv2.TrackerCSRT_create()
        elif self.model == 'siammask':
            # Use OpenCV's TrackerMOSSE as a substitute for SiamMask
            # In a real implementation, you would load the SiamMask model here
            return cv2.legacy.TrackerMOSSE_create()
        else:
            # Default to KCF tracker
            return cv2.TrackerKCF_create()
    
    def init(self, frame, roi):
        """Initialize the tracker with a frame and ROI
        
        Args:
            frame: Initial frame
            roi: Initial ROI bounding box as (x, y, width, height)
        """
        # Convert ROI format from (x, y, w, h) to (x, y, x+w, y+h) for OpenCV tracker
        x, y, w, h = roi
        bbox = (x, y, w, h)
        
        # Initialize the tracker
        self.tracker.init(frame, bbox)
        self.initialized = True
        self.frame_count = 0
    
    def update(self, frame):
        """Update the tracker with a new frame
        
        Args:
            frame: New frame
            
        Returns:
            Updated ROI bounding box and success flag
        """
        if not self.initialized:
            return None, False
        
        # Update the tracker
        success, bbox = self.tracker.update(frame)
        
        # Increment frame count
        self.frame_count += 1
        
        # Check if tracker needs to be reset
        if self.frame_count >= self.update_interval:
            # In a real implementation, you would reinitialize the tracker here
            # based on a more reliable detection method
            self.frame_count = 0
        
        if success:
            # Convert bbox from (x, y, w, h) to our standard format
            x, y, w, h = bbox
            return (int(x), int(y), int(w), int(h)), True
        else:
            return None, False
    
    def reset(self):
        """Reset the tracker state"""
        self.tracker = self._create_tracker()
        self.initialized = False
        self.frame_count = 0

def track_roi_with_deep_tracker(prev_frame, curr_frame, prev_roi, tracker=None):
    """Track ROI using deep learning-based tracker
    
    Args:
        prev_frame: Previous video frame
        curr_frame: Current video frame
        prev_roi: Previous ROI bounding box as (x, y, width, height)
        tracker: Optional existing tracker instance
        
    Returns:
        Updated ROI bounding box and tracker instance
    """
    # Initialize tracker if not provided
    if tracker is None:
        tracker = DeepTracker()
        tracker.init(prev_frame, prev_roi)
    
    # Update tracker with new frame
    new_roi, success = tracker.update(curr_frame)
    
    if success:
        return new_roi, tracker
    else:
        # Tracking failed, reinitialize with face detection
        from src.preprocessing.face_detection import detect_face
        face_rect = detect_face(curr_frame)
        
        if face_rect is not None:
            # Reinitialize tracker with detected face
            tracker.reset()
            tracker.init(curr_frame, face_rect)
            return face_rect, tracker
        else:
            # Fall back to previous ROI if face detection fails
            return prev_roi, tracker