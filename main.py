import cv2
import mediapipe as mp
import time
import os
import numpy as np
from ultralytics import YOLO

# Modules
from gaze import GazeTracking
from emotion import EmotionDetector
from body import BodyLanguage

# --- CONFIGURATION ---
EVIDENCE_PATH = os.path.join(os.path.expanduser("~"), "Desktop", "EVIDENCE_LOCKER")
if not os.path.exists(EVIDENCE_PATH): os.makedirs(EVIDENCE_PATH)

# AI Models
gaze_ai = GazeTracking()
emotion_ai = EmotionDetector()
body_ai = BodyLanguage()
phone_ai = YOLO('yolo11s.pt') 

# MediaPipe
mp_face = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=2)
mp_hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.5)

# --- GAME STATE ---
class SessionState:
    def __init__(self):
        self.score = 100
        self.trust_score = 100
        self.violations_count = 0
        
        # Graph Data (Last 100 frames)
        self.trust_history = [100] * 100
        
        # Timers
        self.gaze_start_time = None
        self.gaze_limit = 10.0 # 10 Seconds Limit
        
        self.last_deduction = 0
        self.deduction_cooldown = 3.0

    def update_graph(self):
        # Add current trust score to history for the graph
        self.trust_history.append(self.trust_score)
        if len(self.trust_history) > 100:
            self.trust_history.pop(0)

    def deduct(self, amount, reason, frame, save_photo=True):
        if time.time() - self.last_deduction > self.deduction_cooldown:
            self.score = max(0, self.score - amount)
            self.violations_count += 1
            self.trust_score = int((self.score / 100) * 100)
            self.last_deduction = time.time()
            
            if save_photo:
                ts = time.strftime("%H-%M-%S")
                fname = f"{EVIDENCE_PATH}/{reason}_{ts}.jpg"
                cv2.imwrite(fname, frame)
                print(f"VIOLATION RECORDED: {fname}")
            
            return True 
        return False

state = SessionState()
cap = cv2.VideoCapture(0)
flash_timer = 0

# Calibration
calib_step = 0 
calib_msgs = ["Look CENTER -> Press 'C'", "Look LEFT -> Press 'L'", "Look RIGHT -> Press 'R'", ""]

# --- UI RENDERER ---
def draw_ui(img, state, status, mood, gaze_status, gaze_timer, calib_msg):
    h, w, _ = img.shape
    
    # 1. Dark Glass Sidebar
    overlay = img.copy()
    cv2.rectangle(overlay, (w-280, 0), (w, h), (15, 15, 15), -1) 
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    cv2.line(img, (w-280, 0), (w-280, h), (50, 50, 50), 2)
    
    font_h = cv2.FONT_HERSHEY_TRIPLEX
    font_b = cv2.FONT_HERSHEY_DUPLEX
    
    # 2. Score
    color = (0, 255, 0) if state.score > 70 else (0, 165, 255) if state.score > 30 else (0, 0, 255)
    cv2.putText(img, str(state.score), (w-200, 80), font_h, 2.2, color, 3)
    cv2.putText(img, "POINTS", (w-190, 110), font_b, 0.5, (150, 150, 150), 1)

    # 3. Trust Bar
    cv2.putText(img, f"TRUST: {state.trust_score}%", (w-260, 160), font_b, 0.6, (255, 255, 255), 1)
    cv2.rectangle(img, (w-260, 175), (w-20, 180), (50, 50, 50), -1)
    bar_w = int(240 * (state.trust_score / 100))
    cv2.rectangle(img, (w-260, 175), (w-260+bar_w, 180), color, -1)
    
    # 4. LIVE INTEGRITY GRAPH
    cv2.putText(img, "INTEGRITY HISTORY", (w-260, 220), font_b, 0.5, (150, 150, 150), 1)
    # Graph Box
    g_x, g_y, g_w, g_h = w-260, 230, 240, 60
    cv2.rectangle(img, (g_x, g_y), (g_x+g_w, g_y+g_h), (30, 30, 30), -1)
    
    # Draw Lines
    points = state.trust_history
    if len(points) > 1:
        for i in range(1, len(points)):
            # Normalize 0-100 score to graph height
            y1 = g_y + g_h - int((points[i-1]/100) * g_h)
            y2 = g_y + g_h - int((points[i]/100) * g_h)
            x1 = g_x + int((i-1) * (g_w/100))
            x2 = g_x + int(i * (g_w/100))
            
            # Color based on value
            line_col = (0, 255, 0) if points[i] > 70 else (0, 0, 255)
            cv2.line(img, (x1, y1), (x2, y2), line_col, 2)

    # 5. Gaze Status
    g_color = (0, 255, 0) 
    if "Left" in gaze_status or "Right" in gaze_status: g_color = (0, 255, 255)
    
    cv2.putText(img, "GAZE STATUS", (w-260, 320), font_b, 0.5, (150, 150, 150), 1)
    cv2.putText(img, gaze_status, (w-260, 350), font_b, 0.7, g_color, 1)

    # 6. Bottom Bar
    bar_color = (0, 200, 0) 
    if "PHONE" in status or "MULTI" in status: bar_color = (0, 0, 255) 
    
    cv2.rectangle(img, (20, h-70), (w-280, h-20), (20, 20, 20), -1)
    cv2.line(img, (20, h-70), (20, h-20), bar_color, 5)
    cv2.putText(img, status.upper(), (40, h-38), font_b, 0.8, (255, 255, 255), 2)
    
    cv2.putText(img, f"Mood: {mood}", (30, 50), font_b, 0.6, (200, 200, 200), 1)

    # 7. Gaze Timer Bar
    if gaze_timer > 0:
        progress = int((gaze_timer / 10.0) * (w-300))
        cv2.rectangle(img, (20, h-10), (20+progress, h-5), (0, 165, 255), -1)

    # 8. Calibration
    if calib_msg:
        text_size = cv2.getTextSize(calib_msg, font_h, 0.8, 2)[0]
        text_x = (w - text_size[0]) // 2
        cv2.rectangle(img, (text_x-20, h//2-40), (text_x+text_size[0]+20, h//2+20), (0,0,0), -1)
        cv2.putText(img, calib_msg, (text_x, h//2), font_h, 0.8, (0, 255, 255), 2)

# --- MAIN LOOP ---
frame_count = 0
last_phone_boxes = []

while True:
    ret, frame = cap.read()
    if not ret: break
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_count += 1
    state.update_graph() # Update history every frame
    
    # --- AUTO QUIT LOGIC ---
    if state.trust_score < 30:
        # Show Red Screen of Death
        overlay = frame.copy()
        overlay[:] = (0, 0, 0)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        cv2.putText(frame, "DISQUALIFIED", (w//2-200, h//2), cv2.FONT_HERSHEY_TRIPLEX, 2, (0, 0, 255), 4)
        cv2.putText(frame, "Trust Score Critical", (w//2-150, h//2+60), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 1)
        cv2.imshow("AURA PROCTOR v15.0", frame)
        cv2.waitKey(3000) # Show for 3 seconds
        break # KILL SWITCH

    current_status = "System Active"
    current_mood = "Scanning..."
    gaze_label = "Uncalibrated"
    
    results = mp_face.process(rgb)
    
    if results.multi_face_landmarks:
        # A. Multi-Person
        if len(results.multi_face_landmarks) > 1:
            current_status = "MULTIPLE PEOPLE DETECTED"
            if state.deduct(20, "Multi_Person", frame, save_photo=True): flash_timer = 5
        
        primary_face = results.multi_face_landmarks[0]
        
        # B. Gaze Tracking
        gaze_label = gaze_ai.get_gaze_status(primary_face, w, h)
        
        if gaze_label != "On Screen" and gaze_label != "Uncalibrated":
            if state.gaze_start_time is None:
                state.gaze_start_time = time.time()
            else:
                elapsed = time.time() - state.gaze_start_time
                # Warning
                current_status = f"{gaze_label} ({10.0-elapsed:.1f}s)"
                
                # Deduct points AND Take Photo after 10s
                if elapsed > state.gaze_limit: 
                    # Changed: save_photo=True
                    if state.deduct(10, "Gaze_Violation", frame, save_photo=True): flash_timer = 5
                    state.gaze_start_time = None 
        else:
            state.gaze_start_time = None
            
        # C. Calibration
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'): gaze_ai.calibrate(primary_face, w, h, "center"); calib_step=1
        elif key == ord('l'): gaze_ai.calibrate(primary_face, w, h, "left"); calib_step=2
        elif key == ord('r'): gaze_ai.calibrate(primary_face, w, h, "right"); calib_step=3
        
        # D. Body Language
        res_hands = mp_hands.process(rgb)
        if res_hands.multi_hand_landmarks:
            for hand_lm in res_hands.multi_hand_landmarks:
                if body_ai.detect_hand_on_face(hand_lm, w, h, primary_face):
                    current_status = "HAND ON FACE"
                    current_mood = "Stressed"

        # E. Emotion
        if frame_count % 10 == 0:
            bbox = (int(primary_face.landmark[234].x*w), int(primary_face.landmark[10].y*h), 
                    int((primary_face.landmark[454].x - primary_face.landmark[234].x)*w), 
                    int((primary_face.landmark[152].y - primary_face.landmark[10].y)*h))
            if current_mood != "Stressed":
                current_mood = emotion_ai.detect_emotion(frame, bbox)

    # 2. PHONE DETECTION
    if frame_count % 5 == 0:
        yolo_res = phone_ai(frame, stream=True, verbose=False)
        last_phone_boxes = []
        for r in yolo_res:
            for box in r.boxes:
                if int(box.cls[0]) == 67 and float(box.conf[0]) > 0.6:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    last_phone_boxes.append((x1, y1, x2, y2))
                    if state.deduct(20, "Phone_Detected", frame, save_photo=True): flash_timer = 5
    
    if last_phone_boxes:
        current_status = "PHONE DETECTED"
        for (x1, y1, x2, y2) in last_phone_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, "PROHIBITED", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    # 3. DRAW UI
    elapsed_gaze = 0
    if state.gaze_start_time: elapsed_gaze = time.time() - state.gaze_start_time
    
    msg = calib_msgs[calib_step] if calib_step < len(calib_msgs) else ""
    draw_ui(frame, state, current_status, current_mood, gaze_label, elapsed_gaze, msg)

    if flash_timer > 0:
        overlay = frame.copy()
        overlay[:] = (0, 0, 255) 
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(frame, "- POINTS", (w//2-100, h//2), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255,255,255), 3)
        flash_timer -= 1

    cv2.imshow("AURA PROCTOR v15.0", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()