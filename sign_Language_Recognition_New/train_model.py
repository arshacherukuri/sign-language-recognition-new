import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

print("Loading dataset...")
df = pd.read_excel('sign_language_dataset.xlsx', sheet_name='Training Dataset')

numeric_features = ['Wrist_Angle_deg', 'Finger1_Curl', 'Finger2_Curl',
                    'Finger3_Curl', 'Finger4_Curl', 'Finger5_Curl', 'Confidence_Score']
categorical_features = ['Hand_Orientation', 'Lighting_Condition', 'Background']

df['Motion_Speed'] = df['Motion_Speed'].fillna('None')
categorical_features.append('Motion_Speed')

X = df[numeric_features + categorical_features]
y = df['Gesture_Label']

print(f"Found {len(X)} samples with {len(y.unique())} signs")

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

model = Pipeline([
    ('prep', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

print("Training...")
model.fit(X, y)

joblib.dump(model, 'sign_model.pkl')
print("✅ Model saved!")