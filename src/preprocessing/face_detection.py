import cv2
import mediapipe as mp
import numpy as np
import yaml
import os

class FaceDetector:
    """Face detection class supporting multiple detection methods"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['preprocessing']['face_detection']
        
        self.model = self.config.get('model', 'mediapipe')
        self.confidence_threshold = self.config.get('confidence_threshold', 0.7)
        
        # Initialize the selected face detector
        if self.model == 'mediapipe':
            self.mp_face_detection = mp.solutions.face_detection
            self.face_detector = self.mp_face_detection.FaceDetection(
                min_detection_confidence=self.confidence_threshold
            )
        elif self.model == 'dlib':
            import dlib
            self.face_detector = dlib.get_frontal_face_detector()
        elif self.model == 'opencv':
            model_path = os.path.join(os.path.dirname(__file__), 
                                     '../../models/haarcascade_frontalface_default.xml')
            self.face_detector = cv2.CascadeClassifier(model_path)
        else:
            raise ValueError(f"Unsupported face detection model: {self.model}")
    
    def detect(self, frame):
        """Detect faces in the input frame
        
        Args:
            frame: Input BGR frame
            
        Returns:
            List of face rectangles as (x, y, width, height)
        """
        if self.model == 'mediapipe':
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_detector.process(rgb_frame)
            
            faces = []
            if results.detections:
                for detection in results.detections:
                    if detection.score[0] >= self.confidence_threshold:
                        bboxC = detection.location_data.relative_bounding_box
                        h, w, _ = frame.shape
                        x = int(bboxC.xmin * w)
                        y = int(bboxC.ymin * h)
                        width = int(bboxC.width * w)
                        height = int(bboxC.height * h)
                        faces.append((x, y, width, height))
            return faces
            
        elif self.model == 'dlib':
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            dlib_faces = self.face_detector(rgb_frame)
            
            faces = []
            for face in dlib_faces:
                x = face.left()
                y = face.top()
                width = face.right() - face.left()
                height = face.bottom() - face.top()
                faces.append((x, y, width, height))
            return faces
            
        elif self.model == 'opencv':
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            opencv_faces = self.face_detector.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30)
            )
            
            faces = []
            for (x, y, width, height) in opencv_faces:
                faces.append((x, y, width, height))
            return faces

def detect_face(frame):
    """Detect a single face in the frame
    
    Args:
        frame: Input video frame
        
    Returns:
        Face rectangle as (x, y, width, height) or None if no face detected
    """
    detector = FaceDetector()
    faces = detector.detect(frame)
    
    if not faces:
        return None
    
    # Return the largest face if multiple faces are detected
    if len(faces) > 1:
        largest_face = max(faces, key=lambda face: face[2] * face[3])
        return largest_face
    
    return faces[0]