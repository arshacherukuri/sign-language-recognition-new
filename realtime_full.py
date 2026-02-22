import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import math

# Load the trained model
try:
    model = joblib.load('sign_model.pkl')
    print("✅ Model loaded successfully!")
except:
    print("❌ Model not found! Please train first.")
    exit()

# CORRECT MediaPipe initialization for your version
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize Hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def calculate_curl(landmarks, tip, pip, mcp):
    """Calculate finger curl (0 = straight, 1 = curled)"""
    a = np.array([landmarks[tip].x, landmarks[tip].y, landmarks[tip].z])
    b = np.array([landmarks[pip].x, landmarks[pip].y, landmarks[pip].z])
    c = np.array([landmarks[mcp].x, landmarks[mcp].y, landmarks[mcp].z])
    
    v1 = a - b
    v2 = c - b
    
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 == 0 or norm2 == 0:
        return 0
    
    cos = np.dot(v1, v2) / (norm1 * norm2)
    cos = max(-1, min(1, cos))
    angle = math.acos(cos)
    
    return min(angle / 2.0, 1.0)

# Start camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open camera!")
    exit()

print("🎥 Camera opened! Press 'q' to quit")
print("Show your hand to the camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break
    
    # Flip horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            # Draw hand landmarks using the correct method
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            
            lm = hand_landmarks.landmark
            
            # Calculate wrist angle
            wrist = np.array([lm[0].x, lm[0].y, lm[0].z])
            middle = np.array([lm[9].x, lm[9].y, lm[9].z])
            angle = math.degrees(math.atan2(middle[1] - wrist[1], middle[0] - wrist[0]))
            
            # Create feature dictionary
            features = {
                'Wrist_Angle_deg': angle,
                'Finger1_Curl': calculate_curl(lm, 4, 3, 2),
                'Finger2_Curl': calculate_curl(lm, 8, 7, 6),
                'Finger3_Curl': calculate_curl(lm, 12, 11, 10),
                'Finger4_Curl': calculate_curl(lm, 16, 15, 14),
                'Finger5_Curl': calculate_curl(lm, 20, 19, 18),
                'Confidence_Score': 0.95,
                'Hand_Orientation': 'Palm_Front',
                'Lighting_Condition': 'Normal',
                'Background': 'White',
                'Motion_Speed': 'None'
            }
            
            # Convert to DataFrame and predict
            df = pd.DataFrame([features])
            try:
                prediction = model.predict(df)[0]
                probability = model.predict_proba(df).max()
                hand_label = handedness.classification[0].label
                
                # Display prediction
                text = f"{hand_label}: {prediction} ({probability:.2f})"
                cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                           1, (0, 255, 0), 2)
                
                # Display curl values
                debug = f"Curls: T:{features['Finger1_Curl']:.2f} I:{features['Finger2_Curl']:.2f}"
                cv2.putText(frame, debug, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, (255, 255, 0), 1)
                
            except Exception as e:
                cv2.putText(frame, "Prediction error", (10, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # Show the frame
    cv2.imshow('Sign Language Recognition', frame)
    
    # Break loop on 'q' press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
print("👋 Program ended")