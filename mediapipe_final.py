import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import math

# Load your model
print("Loading model...")
model = joblib.load('sign_model.pkl')
print("✅ Model loaded!")

# CORRECT MediaPipe initialization
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_finger_curl(landmarks, tip, pip, mcp):
    """Calculate finger curl (0=straight, 1=curled)"""
    tip_p = np.array([landmarks[tip].x, landmarks[tip].y, landmarks[tip].z])
    pip_p = np.array([landmarks[pip].x, landmarks[pip].y, landmarks[pip].z])
    mcp_p = np.array([landmarks[mcp].x, landmarks[mcp].y, landmarks[mcp].z])
    
    v1 = tip_p - pip_p
    v2 = mcp_p - pip_p
    
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 == 0 or norm2 == 0:
        return 0
    
    cos = np.dot(v1, v2) / (norm1 * norm2)
    cos = max(-1, min(1, cos))
    angle = math.acos(cos)
    
    return min(angle / 2.0, 1.0)

def get_wrist_angle(landmarks):
    """Get wrist angle in degrees"""
    wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    middle = np.array([landmarks[9].x, landmarks[9].y, landmarks[9].z])
    
    dx = middle[0] - wrist[0]
    dy = middle[1] - wrist[1]
    
    return math.degrees(math.atan2(dy, dx))

def get_orientation(landmarks):
    """Get hand orientation"""
    wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    index = np.array([landmarks[5].x, landmarks[5].y, landmarks[5].z])
    pinky = np.array([landmarks[17].x, landmarks[17].y, landmarks[17].z])
    
    v1 = index - wrist
    v2 = pinky - wrist
    normal = np.cross(v1, v2)
    
    if abs(normal[2]) > abs(normal[0]) and abs(normal[2]) > abs(normal[1]):
        return 'Palm_Front' if normal[2] < 0 else 'Palm_Back'
    elif abs(normal[1]) > abs(normal[0]):
        return 'Palm_Up' if normal[1] > 0 else 'Palm_Down'
    else:
        return 'Palm_Side'

# Start camera
cap = cv2.VideoCapture(0)
print("🎥 Camera started! Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            # Draw landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            lm = hand_landmarks.landmark
            
            # Extract ALL features
            features = {
                'Wrist_Angle_deg': get_wrist_angle(lm),
                'Finger1_Curl': get_finger_curl(lm, 4, 3, 2),
                'Finger2_Curl': get_finger_curl(lm, 8, 7, 6),
                'Finger3_Curl': get_finger_curl(lm, 12, 11, 10),
                'Finger4_Curl': get_finger_curl(lm, 16, 15, 14),
                'Finger5_Curl': get_finger_curl(lm, 20, 19, 18),
                'Confidence_Score': 0.95,
                'Hand_Orientation': get_orientation(lm),
                'Lighting_Condition': 'Normal',
                'Background': 'White',
                'Motion_Speed': 'None'
            }
            
            # Predict
            df = pd.DataFrame([features])
            pred = model.predict(df)[0]
            prob = model.predict_proba(df).max()
            hand = handedness.classification[0].label
            
            # Show prediction
            text = f"{hand}: {pred} ({prob:.2f})"
            cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            
            # Show features
            debug = f"T:{features['Finger1_Curl']:.2f} I:{features['Finger2_Curl']:.2f} M:{features['Finger3_Curl']:.2f}"
            cv2.putText(frame, debug, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
    
    cv2.imshow('Sign Language Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()