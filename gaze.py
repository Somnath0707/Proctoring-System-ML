import cv2
import numpy as np
import math

class GazeTracking:
    def __init__(self):
        # MediaPipe Landmark indices
        self.LEFT_IRIS = 473
        self.LEFT_EYE_INNER = 263
        self.LEFT_EYE_OUTER = 362
        
        self.RIGHT_IRIS = 468
        self.RIGHT_EYE_INNER = 133
        self.RIGHT_EYE_OUTER = 33

        # Calibration storage
        self.center_ratio = 0.5
        self.left_edge_ratio = 0.6  # Defaults
        self.right_edge_ratio = 0.4
        self.calibrated = False

    def get_ratio(self, face_landmarks, width, height):
        # 1. Get Coordinates
        li = face_landmarks.landmark[self.LEFT_IRIS]
        lc_in = face_landmarks.landmark[self.LEFT_EYE_INNER]
        lc_out = face_landmarks.landmark[self.LEFT_EYE_OUTER]

        # 2. Convert to Pixels
        li_x, _ = int(li.x * width), int(li.y * height)
        in_x, _ = int(lc_in.x * width), int(lc_in.y * height)
        out_x, _ = int(lc_out.x * width), int(lc_out.y * height)

        # 3. Calculate distance (Iris position between corners)
        # 0.0 = Outer Corner, 1.0 = Inner Corner (approximately)
        total_dist = in_x - out_x
        dist_to_iris = li_x - out_x
        
        if total_dist == 0: return 0.5
        
        ratio = dist_to_iris / total_dist
        return ratio

    def calibrate(self, face_landmarks, w, h, stage):
        """
        stage: 'center', 'left', 'right'
        """
        current_ratio = self.get_ratio(face_landmarks, w, h)
        
        if stage == "center":
            self.center_ratio = current_ratio
        elif stage == "left":
            self.left_edge_ratio = current_ratio # Example: 0.7
        elif stage == "right":
            self.right_edge_ratio = current_ratio # Example: 0.3
            self.calibrated = True

    def get_gaze_status(self, face_landmarks, w, h):
        if not self.calibrated:
            return "Uncalibrated"

        ratio = self.get_ratio(face_landmarks, w, h)

        # Buffer: How far past the edge before we call it "OFF SCREEN"
        buffer = 0.05 

        if ratio > (self.left_edge_ratio + buffer):
            return "LOOKING AWAY (Left)"
        elif ratio < (self.right_edge_ratio - buffer):
            return "LOOKING AWAY (Right)"
        else:
            return "On Screen"