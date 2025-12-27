import cv2
import numpy as np
import yaml

class KLTTracker:
    """Kanade-Lucas-Tomasi (KLT) feature tracker"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['tracking']['klt_params']
        
        self.max_corners = self.config.get('max_corners', 100)
        self.quality_level = self.config.get('quality_level', 0.3)
        self.min_distance = self.config.get('min_distance', 7)
        self.block_size = self.config.get('block_size', 7)
        
        # Parameters for Lucas-Kanade optical flow
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Initialize state variables
        self.prev_gray = None
        self.prev_points = None
    
    def detect_features(self, frame, roi=None):
        """Detect features in the frame
        
        Args:
            frame: Input BGR frame
            roi: Optional ROI to focus on
            
        Returns:
            Detected feature points
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply ROI if provided
        if roi is not None:
            x, y, w, h = roi
            mask = np.zeros_like(gray)
            mask[y:y+h, x:x+w] = 255
        else:
            mask = None
        
        # Detect features
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=self.block_size,
            mask=mask
        )
        
        # Update state
        self.prev_gray = gray
        self.prev_points = points
        
        return points
    
    def track(self, frame):
        """Track features in the new frame
        
        Args:
            frame: New BGR frame
            
        Returns:
            Tracked points and status
        """
        if self.prev_gray is None or self.prev_points is None:
            # No previous frame, detect features
            return self.detect_features(frame), None
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate optical flow
        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_points,
            None,
            **self.lk_params
        )
        
        # Filter out points where the flow wasn't found
        good_new = new_points[status == 1]
        good_old = self.prev_points[status == 1]
        
        # Update state
        self.prev_gray = gray
        self.prev_points = good_new.reshape(-1, 1, 2)
        
        return good_new, good_old
    
    def reset(self):
        """Reset the tracker state"""
        self.prev_gray = None
        self.prev_points = None

def track_roi_with_klt(prev_frame, curr_frame, prev_roi):
    """Track ROI using KLT tracker
    
    Args:
        prev_frame: Previous video frame
        curr_frame: Current video frame
        prev_roi: Previous ROI bounding box as (x, y, width, height)
        
    Returns:
        Updated ROI bounding box
    """
    # Initialize KLT tracker
    tracker = KLTTracker()
    
    # Detect features in the previous frame within the ROI
    tracker.detect_features(prev_frame, prev_roi)
    
    # Track features in the current frame
    new_points, old_points = tracker.track(curr_frame)
    
    if new_points is None or len(new_points) < 10:
        # Not enough points tracked, return the previous ROI
        return prev_roi
    
    # Calculate the average displacement
    dx = np.mean(new_points[:, 0] - old_points[:, 0])
    dy = np.mean(new_points[:, 1] - old_points[:, 1])
    
    # Update ROI position
    x, y, w, h = prev_roi
    new_x = int(x + dx)
    new_y = int(y + dy)
    
    # Ensure the ROI stays within the frame boundaries
    new_x = max(0, min(new_x, curr_frame.shape[1] - w))
    new_y = max(0, min(new_y, curr_frame.shape[0] - h))
    
    return (new_x, new_y, w, h)