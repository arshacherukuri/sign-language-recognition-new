import cv2
import numpy as np
import pandas as pd
import joblib
import math

# Load your model
print("Loading model...")
model = joblib.load('sign_model.pkl')
print("✅ Model loaded!")
print(f"Model can predict {len(model.classes_)} different signs")

# Simple skin color detection
def detect_hand(frame):
    # Convert to YCrCb color space (better for skin detection)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    
    # Skin color range in YCrCb
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    
    # Create mask
    mask = cv2.inRange(ycrcb, lower, upper)
    
    # Clean up mask
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get largest contour
        hand = max(contours, key=cv2.contourArea)
        if cv2.contourArea(hand) > 5000:  # Minimum area
            return hand, mask
    return None, mask

def extract_features_from_contour(contour, frame_shape):
    """
    Extract features from hand contour that match your dataset
    """
    # Get bounding box
    x, y, w, h = cv2.boundingRect(contour)
    
    # Calculate aspect ratio (related to wrist angle)
    aspect_ratio = h / (w + 1e-6)
    
    # Calculate solidity (area / convex hull area)
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / (hull_area + 1e-6)
    
    # Calculate extent (area / bounding box area)
    bbox_area = w * h
    extent = area / (bbox_area + 1e-6)
    
    # Calculate approximate finger curls based on convexity defects
    hull = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, hull)
    
    finger_curls = [0.5, 0.5, 0.5, 0.5, 0.5]  # default values
    
    if defects is not None:
        num_defects = len(defects)
        # More defects usually means more curled fingers
        curl_factor = min(num_defects / 10, 1.0)
        for i in range(min(5, num_defects)):
            finger_curls[i] = curl_factor
    
    # Estimate wrist angle from bounding box orientation
    # Get orientation of contour
    if len(contour) >= 5:
        (cx, cy), (MA, ma), angle = cv2.fitEllipse(contour)
        wrist_angle = angle
    else:
        wrist_angle = 0
    
    # Determine hand orientation based on position in frame
    center_y = y + h/2
    frame_center_y = frame_shape[0] / 2
    
    if center_y < frame_center_y - 50:
        orientation = 'Palm_Up'
    elif center_y > frame_center_y + 50:
        orientation = 'Palm_Down'
    elif w > h:
        orientation = 'Palm_Side'
    else:
        orientation = 'Palm_Front'
    
    # Create feature dictionary matching your dataset
    features = {
        'Wrist_Angle_deg': wrist_angle,
        'Finger1_Curl': finger_curls[0],
        'Finger2_Curl': finger_curls[1],
        'Finger3_Curl': finger_curls[2],
        'Finger4_Curl': finger_curls[3],
        'Finger5_Curl': finger_curls[4],
        'Confidence_Score': solidity,  # using solidity as confidence
        'Hand_Orientation': orientation,
        'Lighting_Condition': 'Normal',
        'Background': 'White',
        'Motion_Speed': 'None'
    }
    
    return features

# Start camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not found!")
    exit()

print("✅ Camera found!")
print("🎥 Press 'q' to quit")
print("🤚 Showing REAL predictions from your dataset...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    frame_shape = frame.shape
    
    # Detect hand
    hand_contour, mask = detect_hand(frame)
    
    if hand_contour is not None:
        # Draw hand contour
        cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(hand_contour)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Extract features from contour
        features = extract_features_from_contour(hand_contour, frame_shape)
        
        # Convert to DataFrame
        df = pd.DataFrame([features])
        
        # Make REAL prediction using your model
        try:
            prediction = model.predict(df)[0]
            probabilities = model.predict_proba(df)[0]
            confidence = max(probabilities)
            
            # Show prediction
            text = f"Prediction: {prediction} ({confidence:.2f})"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)
            
            # Show features
            feature_text = f"Angle:{features['Wrist_Angle_deg']:.1f} "
            feature_text += f"Solid:{features['Confidence_Score']:.2f}"
            cv2.putText(frame, feature_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Show orientation
            cv2.putText(frame, features['Hand_Orientation'], (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Show all 5 finger curls
            curl_text = f"Curls: {features['Finger1_Curl']:.2f} {features['Finger2_Curl']:.2f} {features['Finger3_Curl']:.2f}"
            cv2.putText(frame, curl_text, (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
        except Exception as e:
            cv2.putText(frame, f"Error: {str(e)[:20]}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # Show both windows
    cv2.imshow('Sign Language Recognition - REAL Predictions', frame)
    cv2.imshow('Skin Mask', mask)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Program ended")