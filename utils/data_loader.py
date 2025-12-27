import os
import numpy as np
import cv2
import yaml

class DataLoader:
    """Data loader for rPPG datasets"""
    
    def __init__(self, config_path="config/dataset_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['datasets']
        
        self.dataset_name = None
        self.dataset_path = None
        self.fps = None
        self.video_format = None
        self.ground_truth_format = None
    
    def set_dataset(self, dataset_name):
        """Set the dataset to use
        
        Args:
            dataset_name: Name of the dataset
        """
        if dataset_name not in self.config:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        self.dataset_name = dataset_name
        dataset_config = self.config[dataset_name]
        self.dataset_path = dataset_config['path']
        self.fps = dataset_config.get('fps', 30)
        self.video_format = dataset_config.get('video_format', '.avi')
        self.ground_truth_format = dataset_config.get('ground_truth_format', '.txt')
    
    def get_subject_list(self):
        """Get list of subjects in the dataset
        
        Returns:
            List of subject IDs
        """
        if self.dataset_name is None:
            raise ValueError("Dataset not set. Call set_dataset() first.")
        
        # Get list of subjects based on video files
        subjects = []
        for file in os.listdir(self.dataset_path):
            if file.endswith(self.video_format):
                subject_id = file.split('.')[0]  # Remove extension
                subjects.append(subject_id)
        
        return sorted(subjects)
    
    def load_video(self, subject_id):
        """Load video for a subject
        
        Args:
            subject_id: Subject ID
            
        Returns:
            Video capture object
        """
        if self.dataset_name is None:
            raise ValueError("Dataset not set. Call set_dataset() first.")
        
        video_path = os.path.join(self.dataset_path, f"{subject_id}{self.video_format}")
        if not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")
        
        return cv2.VideoCapture(video_path)
    
    def load_ground_truth(self, subject_id):
        """Load ground truth data for a subject
        
        Args:
            subject_id: Subject ID
            
        Returns:
            Ground truth data
        """
        if self.dataset_name is None:
            raise ValueError("Dataset not set. Call set_dataset() first.")
        
        gt_path = os.path.join(self.dataset_path, f"{subject_id}{self.ground_truth_format}")
        if not os.path.exists(gt_path):
            raise ValueError(f"Ground truth file not found: {gt_path}")
        
        # Load ground truth data based on format
        if self.ground_truth_format == '.txt':
            return self._load_txt_ground_truth(gt_path)
        elif self.ground_truth_format == '.mat':
            return self._load_mat_ground_truth(gt_path)
        else:
            raise ValueError(f"Unsupported ground truth format: {self.ground_truth_format}")
    
    def _load_txt_ground_truth(self, gt_path):
        """Load ground truth data from text file"""
        # Assuming the file contains pulse signal values, one per line
        with open(gt_path, 'r') as file:
            lines = file.readlines()
        
        # Convert to numpy array
        gt_signal = np.array([float(line.strip()) for line in lines])
        
        return gt_signal
    
    def _load_mat_ground_truth(self, gt_path):
        """Load ground truth data from MAT file"""
        try:
            from scipy.io import loadmat
            mat_data = loadmat(gt_path)
            
            # Assuming the MAT file contains a variable named 'pulse' or 'BVP'
            if 'pulse' in mat_data:
                gt_signal = mat_data['pulse'].flatten()
            elif 'BVP' in mat_data:
                gt_signal = mat_data['BVP'].flatten()
            else:
                # Try to find any variable that might contain the pulse signal
                for key in mat_data.keys():
                    if key.startswith('__'):  # Skip metadata
                        continue
                    if isinstance(mat_data[key], np.ndarray) and len(mat_data[key].shape) <= 2:
                        gt_signal = mat_data[key].flatten()
                        break
                else:
                    raise ValueError(f"Could not find pulse signal in MAT file: {gt_path}")
            
            return gt_signal
        except ImportError:
            raise ImportError("scipy.io is required to load MAT files")
    
    def load_frames(self, subject_id, start_frame=0, num_frames=300):
        """Load frames from a video
        
        Args:
            subject_id: Subject ID
            start_frame: Starting frame index
            num_frames: Number of frames to load
            
        Returns:
            List of frames
        """
        # Load video
        cap = self.load_video(subject_id)
        
        # Set starting frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Read frames
        frames = []
        for _ in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        
        # Release video
        cap.release()
        
        return frames

def load_dataset_sample(dataset_name, subject_id, start_frame=0, num_frames=300):
    """Load a sample from a dataset
    
    Args:
        dataset_name: Name of the dataset
        subject_id: Subject ID
        start_frame: Starting frame index
        num_frames: Number of frames to load
        
    Returns:
        Tuple of (frames, ground_truth)
    """
    # Create data loader
    loader = DataLoader()
    loader.set_dataset(dataset_name)
    
    # Load frames
    frames = loader.load_frames(subject_id, start_frame, num_frames)
    
    # Load ground truth
    try:
        ground_truth = loader.load_ground_truth(subject_id)
        
        # Trim ground truth to match frames
        if len(ground_truth) > start_frame + len(frames):
            ground_truth = ground_truth[start_frame:start_frame + len(frames)]
        elif len(ground_truth) < start_frame + len(frames):
            # Pad ground truth if it's shorter than the frames
            pad_length = start_frame + len(frames) - len(ground_truth)
            ground_truth = np.pad(ground_truth, (0, pad_length), 'edge')
            ground_truth = ground_truth[start_frame:start_frame + len(frames)]
    except Exception as e:
        print(f"Warning: Could not load ground truth: {e}")
        ground_truth = None
    
    return frames, ground_truth