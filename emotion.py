from deepface import DeepFace

class EmotionDetector:
    def __init__(self):
        self.frame_count = 0
        self.last_status = "Scanning..."
        self.skip_frames = 5 # Check every 5th frame to save speed

    def detect_emotion(self, frame, face_bbox):
        self.frame_count += 1
        
        # Optimization: Don't run DeepFace every single millisecond
        if self.frame_count % self.skip_frames != 0:
            return self.last_status

        x, y, w, h = face_bbox
        
        # Validation: Ignore tiny faces (noise)
        if w < 40 or h < 40: 
            return self.last_status

        # Add padding to face crop (DeepFace likes seeing hair/chin too)
        padding = 10
        h_img, w_img, _ = frame.shape
        x, y = max(0, x-padding), max(0, y-padding)
        w, h = min(w_img-x, w+2*padding), min(h_img-y, h+2*padding)
        
        face_roi = frame[y:y+h, x:x+w]

        try:
            # 1. Analyze
            # enforce_detection=False is key! It stops the crash if face is blurry.
            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False, verbose=False)
            emotions = result[0]['emotion']

            # 2. Logic for Proctoring
            fear = emotions['fear']
            angry = emotions['angry']
            happy = emotions['happy']
            neutral = emotions['neutral']
            surprise = emotions['surprise']

            # Thresholds for "Suspicious" emotions
            if fear > 25 or surprise > 40:
                self.last_status = f"PANIC/SHOCK ({int(max(fear, surprise))}%)"
            elif (angry + emotions['disgust']) > 25:
                self.last_status = "STRESSED/FRUSTRATED"
            elif happy > 60:
                self.last_status = "Suspiciously Happy"
            else:
                self.last_status = "Focused"

        except Exception as e:
            # If DeepFace fails this frame, keep the old status but don't crash
            pass
            
        return self.last_status