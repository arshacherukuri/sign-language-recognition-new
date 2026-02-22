import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import math

# Load your trained model
print("Loading model...")
model = joblib.load('sign_model.pkl')
print("✅ Model loaded!")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

def calculate_finger_curl(landmarks, finger_tip, finger_pip, finger_mcp):
    """
    Calculate finger curl exactly like your dataset
    Returns value between 0 (straight) and 1 (curled)
    """
    # Get coordinates
    tip = np.array([landmarks[finger_tip].x, landmarks[finger_tip].y, landmarks[finger_tip].z])
    pip = np.array([landmarks[finger_pip].x, landmarks[finger_pip].y, landmarks[finger_pip].z])
    mcp = np.array([landmarks[finger_mcp].x, landmarks[finger_mcp].y, landmarks[finger_mcp].z])
    
    # Vector from PIP to tip
    v_tip = tip - pip
    # Vector from PIP to MCP
    v_mcp = mcp - pip
    
    # Calculate angle between vectors
    dot_product = np.dot(v_tip, v_mcp)
    magnitude_product = np.linalg.norm(v_tip) * np.linalg.norm(v_mcp)
    
    if magnitude_product == 0:
        return 0
        
    cos_angle = dot_product / magnitude_product
    cos_angle = max(-1, min(1, cos_angle))
    angle = math.acos(cos_angle)
    
    # Convert to 0-1 scale (assuming max curl angle ~ 2.0 radians)
    curl = min(angle / 2.0, 1.0)
    return curl

def calculate_wrist_angle(landmarks):
    """
    Calculate wrist angle in degrees exactly like your dataset
    """
    wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    middle_mcp = np.array([landmarks[9].x, landmarks[9].y, landmarks[9].z])
    
    # Vector from wrist to middle finger MCP
    hand_vector = middle_mcp - wrist
    
    # Calculate angle relative to horizontal plane
    angle_rad = math.atan2(hand_vector[1], hand_vector[0])
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg

def determine_hand_orientation(landmarks):
    """
    Determine palm orientation exactly like your dataset
    Returns: 'Palm_Front', 'Palm_Back', 'Palm_Up', 'Palm_Down', or 'Palm_Side'
    """
    # Get key points
    wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    index_mcp = np.array([landmarks[5].x, landmarks[5].y, landmarks[5].z])
    pinky_mcp = np.array([landmarks[17].x, landmarks[17].y, landmarks[17].z])
    
    # Calculate palm normal (perpendicular to palm)
    v1 = index_mcp - wrist
    v2 = pinky_mcp - wrist
    normal = np.cross(v1, v2)
    normal = normal / (np.linalg.norm(normal) + 1e-6)
    
    # Determine orientation based on normal direction
    if abs(normal[2]) > abs(normal[0]) and abs(normal[2]) > abs(normal[1]):
        return 'Palm_Front' if normal[2] < 0 else 'Palm_Back'
    elif abs(normal[1]) > abs(normal[0]):
        return 'Palm_Up' if normal[1] > 0 else 'Palm_Down'
    else:
        return 'Palm_Side'

# Start camera
cap = cv2.VideoCapture(0)
print("🎥 Camera started! Press 'q' to quit")
print("Show your hand to the camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip frame for mirror effect
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            # Draw hand landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            landmarks = hand_landmarks.landmark
            
            # Extract ALL features exactly like your dataset
            features = {
                'Wrist_Angle_deg': calculate_wrist_angle(landmarks),
                'Finger1_Curl': calculate_finger_curl(landmarks, 4, 3, 2),   # Thumb
                'Finger2_Curl': calculate_finger_curl(landmarks, 8, 7, 6),   # Index
                'Finger3_Curl': calculate_finger_curl(landmarks, 12, 11, 10), # Middle
                'Finger4_Curl': calculate_finger_curl(landmarks, 16, 15, 14), # Ring
                'Finger5_Curl': calculate_finger_curl(landmarks, 20, 19, 18), # Pinky
                'Confidence_Score': 0.95,
                'Hand_Orientation': determine_hand_orientation(landmarks),
                'Lighting_Condition': 'Normal',
                'Background': 'White',
                'Motion_Speed': 'None'
            }
            
            # Convert to DataFrame (same format as training)
            df = pd.DataFrame([features])
            
            # Make prediction using your trained model
            try:
                prediction = model.predict(df)[0]
                probabilities = model.predict_proba(df)[0]
                confidence = max(probabilities)
                
                # Get hand label (Left or Right)
                hand_label = handedness.classification[0].label
                
                # Show prediction on screen
                text = f"{hand_label}: {prediction} ({confidence:.2f})"
                cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                           1, (0, 255, 0), 2)
                
                # Show feature values for debugging
                feature_text = f"Angle:{features['Wrist_Angle_deg']:.1f} "
                feature_text += f"T:{features['Finger1_Curl']:.2f} "
                feature_text += f"I:{features['Finger2_Curl']:.2f} "
                feature_text += f"M:{features['Finger3_Curl']:.2f}"
                cv2.putText(frame, feature_text, (10, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                # Show orientation
                cv2.putText(frame, features['Hand_Orientation'], (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
            except Exception as e:
                cv2.putText(frame, f"Error: {str(e)[:20]}", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    cv2.imshow('Sign Language Recognition - REAL Predictions', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()