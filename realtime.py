import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import math

# FIXED: This is the correct way to import for MediaPipe 0.10.x
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2

# Load the trained model
print("Loading model...")
model = joblib.load('sign_model.pkl')
print("✅ Model loaded!")

# Setup MediaPipe for hand detection
mp_hands = solutions.hands
mp_drawing = solutions.drawing_utils
mp_drawing_styles = solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def calculate_finger_curl(landmarks, tip_idx, pip_idx, mcp_idx):
    """Calculate how curled a finger is (0 = straight, 1 = fully curled)"""
    tip = np.array([landmarks[tip_idx].x, landmarks[tip_idx].y, landmarks[tip_idx].z])
    pip = np.array([landmarks[pip_idx].x, landmarks[pip_idx].y, landmarks[pip_idx].z])
    mcp = np.array([landmarks[mcp_idx].x, landmarks[mcp_idx].y, landmarks[mcp_idx].z])
    
    v1 = tip - pip
    v2 = mcp - pip
    
    dot = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    if norm_v1 == 0 or norm_v2 == 0:
        return 0
    
    cos_angle = dot / (norm_v1 * norm_v2)
    cos_angle = max(-1, min(1, cos_angle))
    angle = math.acos(cos_angle)
    
    curl = min(angle / 2.0, 1.0)
    return curl

def calculate_wrist_angle(landmarks):
    """Estimate wrist angle in degrees"""
    wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    middle_mcp = np.array([landmarks[9].x, landmarks[9].y, landmarks[9].z])
    
    dx = middle_mcp[0] - wrist[0]
    dy = middle_mcp[1] - wrist[1]
    
    angle = math.degrees(math.atan2(dy, dx))
    return angle

def get_hand_orientation(landmarks):
    """Determine which way the palm is facing"""
    wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    index_mcp = np.array([landmarks[5].x, landmarks[5].y, landmarks[5].z])
    pinky_mcp = np.array([landmarks[17].x, landmarks[17].y, landmarks[17].z])
    
    v1 = index_mcp - wrist
    v2 = pinky_mcp - wrist
    normal = np.cross(v1, v2)
    
    abs_x = abs(normal[0])
    abs_y = abs(normal[1])
    abs_z = abs(normal[2])
    
    if abs_z > abs_x and abs_z > abs_y:
        return 'Palm_Front' if normal[2] < 0 else 'Palm_Back'
    elif abs_y > abs_x:
        return 'Palm_Up' if normal[1] > 0 else 'Palm_Down'
    else:
        return 'Palm_Side'

# Start webcam
cap = cv2.VideoCapture(0)
print("🎥 Webcam started! Press 'q' to quit")
print("Show your hand to the camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            # Draw hand skeleton
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            
            landmarks = hand_landmarks.landmark
            
            features = {
                'Wrist_Angle_deg': calculate_wrist_angle(landmarks),
                'Finger1_Curl': calculate_finger_curl(landmarks, 4, 3, 2),
                'Finger2_Curl': calculate_finger_curl(landmarks, 8, 7, 6),
                'Finger3_Curl': calculate_finger_curl(landmarks, 12, 11, 10),
                'Finger4_Curl': calculate_finger_curl(landmarks, 16, 15, 14),
                'Finger5_Curl': calculate_finger_curl(landmarks, 20, 19, 18),
                'Confidence_Score': 0.95,
                'Hand_Orientation': get_hand_orientation(landmarks),
                'Lighting_Condition': 'Normal',
                'Background': 'White',
                'Motion_Speed': 'None'
            }
            
            df = pd.DataFrame([features])
            
            try:
                pred = model.predict(df)[0]
                proba = model.predict_proba(df).max()
                hand_label = handedness.classification[0].label
                
                text = f"{hand_label}: {pred} ({proba:.2f})"
                cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                
                debug = f"Angle:{features['Wrist_Angle_deg']:.1f} C1:{features['Finger1_Curl']:.2f} C2:{features['Finger2_Curl']:.2f}"
                cv2.putText(frame, debug, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
                
            except Exception as e:
                print(f"Error: {e}")
    
    cv2.imshow('Sign Language Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()