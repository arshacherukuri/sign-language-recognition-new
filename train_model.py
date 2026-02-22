import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

print("Loading dataset...")
# Load the dataset
df = pd.read_excel('sign_language_dataset.xlsx', sheet_name='Training Dataset')

# Define which columns are numbers and which are categories
numeric_features = ['Wrist_Angle_deg', 'Finger1_Curl', 'Finger2_Curl',
                    'Finger3_Curl', 'Finger4_Curl', 'Finger5_Curl', 'Confidence_Score']
categorical_features = ['Hand_Orientation', 'Lighting_Condition', 'Background']

# Fix the Motion_Speed column (it has 'N/A' for static gestures)
df['Motion_Speed'] = df['Motion_Speed'].fillna('None')
categorical_features.append('Motion_Speed')

# Separate features (X) and labels (y)
X = df[numeric_features + categorical_features]
y = df['Gesture_Label']

print(f"Found {len(X)} samples with {len(y.unique())} different signs")

# Create a preprocessing pipeline
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),  # scale numbers
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)  # convert categories to numbers
])

# Create the full pipeline with a Random Forest classifier
model = Pipeline([
    ('prep', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train the model
print("Training model...")
model.fit(X, y)

# Save the model to a file
joblib.dump(model, 'sign_model.pkl')
print("✅ Model saved as sign_model.pkl")
print("✅ Training complete!")