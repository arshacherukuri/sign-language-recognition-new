import cv2
import cvzone
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import pandas as pd
import joblib
import math

# Load your trained model
print("Loading model...")
try:
    model = joblib.load('sign_model.pkl')
    print("✅ Model loaded!")
except:
    print("❌ No model found. Please run train_model.py first")
    exit()

# Initialize hand detector
detector = HandDetector(detectionCon=0.8, maxHands=2)

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # width
cap.set(4, 480)  # height

print("🎥 Camera started! Press 'q' to quit")

while True:
    success, img = cap.read()
    if not success:
        break
    
    # Flip image horizontally for mirror effect
    img = cv2.flip(img, 1)
    
    # Find hands
    hands, img = detector.findHands(img, flipType=False)
    
    if hands:
        for hand in hands:
            # Get hand type (Left or Right)
            hand_type = hand["type"]
            
            # Get landmarks
            lmList = hand["lmList"]  # List of 21 landmarks
            
            # Calculate finger curls (simplified)
            # For each finger, check if tip is above/below certain point
            fingers = detector.fingersUp(hand)
            
            # Convert to curl values (0-1) - opposite of fingers up
            curls = [1 - f for f in fingers]
            
            # Calculate wrist angle (simplified)
            wrist = lmList[0]
            middle_mcp = lmList[9]
            angle = math.degrees(math.atan2(middle_mcp[1] - wrist[1], 
                                           middle_mcp[0] - wrist[0]))
            
            # Determine hand orientation (simplified)
            # Using palm center and direction
            orientation = "Palm_Front"  # default
            
            # Create feature dictionary
            features = {
                'Wrist_Angle_deg': angle,
                'Finger1_Curl': curls[0],  # thumb
                'Finger2_Curl': curls[1],  # index
                'Finger3_Curl': curls[2],  # middle
                'Finger4_Curl': curls[3],  # ring
                'Finger5_Curl': curls[4],  # pinky
                'Confidence_Score': 0.95,
                'Hand_Orientation': orientation,
                'Lighting_Condition': 'Normal',
                'Background': 'White',
                'Motion_Speed': 'None'
            }
            
            # Make prediction
            try:
                df = pd.DataFrame([features])
                prediction = model.predict(df)[0]
                probability = model.predict_proba(df).max()
                
                # Display prediction
                text = f"{hand_type}: {prediction} ({probability:.2f})"
                cv2.putText(img, text, (10, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                
                # Show finger curls
                curl_text = f"Curls: T:{curls[0]:.1f} I:{curls[1]:.1f} M:{curls[2]:.1f}"
                cv2.putText(img, curl_text, (10, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
                
            except Exception as e:
                print(f"Prediction error: {e}")
    
    # Show the image
    cv2.imshow("Sign Language Recognition", img)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()