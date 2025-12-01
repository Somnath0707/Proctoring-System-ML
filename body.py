import math

class BodyLanguage:
    def __init__(self):
        # Face Mesh Landmark 10 is the Forehead
        self.FOREHEAD_INDEX = 10 
        # Hand Landmark 12 is Middle Finger Tip, 8 is Index Finger, 16 is Ring Finger
        self.FINGER_TIPS = [8, 12, 16] 

    def detect_hand_on_face(self, hand_landmarks, w, h, face_landmarks):
        """
        Precise Geometry Check: Are fingertips touching the forehead?
        Requires passing 'face_mesh_results' (face_landmarks) to get accurate forehead location.
        """
        if not face_landmarks: return None
        
        # Get Forehead coordinates from the face landmarks
        forehead = face_landmarks.landmark[self.FOREHEAD_INDEX]
        fx, fy = int(forehead.x * w), int(forehead.y * h)
        
        # Calculate Face Scale (distance between temples) to normalize threshold
        # Landmark 226 (Left Temple) to 446 (Right Temple)
        left = face_landmarks.landmark[226]
        right = face_landmarks.landmark[446]
        face_width = math.hypot((left.x - right.x)*w, (left.y - right.y)*h)
        
        # Threshold: Hand must be within 40% of face width to count as touching
        # This scales automatically whether you are close to or far from the camera
        threshold = face_width * 0.4 

        # Check distances for all main fingertips
        for idx in self.FINGER_TIPS:
            finger = hand_landmarks.landmark[idx]
            hx, hy = int(finger.x * w), int(finger.y * h)
            
            # Euclidean Distance between Finger and Forehead
            if math.hypot(hx - fx, hy - fy) < threshold: 
                return "Hand on Head"
                
        return None