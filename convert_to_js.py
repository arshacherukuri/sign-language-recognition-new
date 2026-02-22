import pandas as pd
import json

# Load the Excel file – make sure the filename matches yours exactly
df = pd.read_excel('sign_language_dataset.xlsx', sheet_name='Training Dataset')

# Features we need (same order as used in training)
numeric_features = ['Wrist_Angle_deg', 'Finger1_Curl', 'Finger2_Curl',
                    'Finger3_Curl', 'Finger4_Curl', 'Finger5_Curl', 'Confidence_Score']
categorical_features = ['Hand_Orientation', 'Lighting_Condition', 'Background', 'Motion_Speed']

# Fill missing Motion_Speed with 'None'
df['Motion_Speed'] = df['Motion_Speed'].fillna('None')

# Keep only needed columns
data = df[['Gesture_Label'] + numeric_features + categorical_features].copy()

# Compute min and max for scaling numeric features
min_vals = data[numeric_features].min().to_dict()
max_vals = data[numeric_features].max().to_dict()

# Build a list of samples
samples = []
for _, row in data.iterrows():
    sample = {
        'label': row['Gesture_Label'],
        'num': {feat: row[feat] for feat in numeric_features},
        'cat': {feat: row[feat] for feat in categorical_features}
    }
    samples.append(sample)

# Write everything to a JavaScript file
with open('training_data.js', 'w') as f:
    f.write('// Auto‑generated training data for sign language recognition\n')
    f.write(f'const trainingSamples = {json.dumps(samples, indent=2)};\n\n')
    f.write(f'const numericMin = {json.dumps(min_vals, indent=2)};\n')
    f.write(f'const numericMax = {json.dumps(max_vals, indent=2)};\n')

print("Done! training_data.js has been created.")