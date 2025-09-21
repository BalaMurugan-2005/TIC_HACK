import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# Correct file path using raw string
csv_path = r"C:\Users\Balamurugan P\OneDrive\Desktop\new\AgriTech\static\Crop Yield Prediction\data\crop_yield_dataset.csv"

# Alternative using forward slashes
# csv_path = "C:/Users/Balamurugan P/OneDrive/Desktop/new/AgriTech/static/Crop Yield Prediction/data/crop_yield_dataset.csv"

try:
    # Load dataset 
    df = pd.read_csv(csv_path)
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
except FileNotFoundError:
    print(f"Error: File not found at {csv_path}")
    print("Please check the file path and make sure the CSV file exists.")
    exit()
except Exception as e:
    print(f"Error loading CSV file: {e}")
    exit()

# Rename columns if needed - make them more consistent
df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()
print(f"Cleaned columns: {list(df.columns)}")

# Check if required columns exist
required_columns = ['area', 'item', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'hg/ha_yield']
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    print(f"Missing columns: {missing_columns}")
    print("Please check your CSV file structure.")
    exit()

# Display basic info
print(f"\nDataset info:")
print(f"Number of records: {len(df)}")
print(f"Unique areas: {df['area'].nunique()}")
print(f"Unique crops: {df['item'].nunique()}")
print(f"Yield range: {df['hg/ha_yield'].min()} - {df['hg/ha_yield'].max()}")

# Encode categorical variables
le_area = LabelEncoder()
le_item = LabelEncoder()

df['area_encoded'] = le_area.fit_transform(df['area'])
df['item_encoded'] = le_item.fit_transform(df['item'])

# Feature selection
features = ['area_encoded', 'item_encoded', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']
target = 'hg/ha_yield'

X = df[features]
y = df[target]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print(f"\nModel trained successfully!")
print(f"R² Score: {r2:.4f} ({r2 * 100:.2f}%)")
print(f"RMSE: {rmse:.2f}")
print(f"MSE: {mse:.2f}")

# Save model and encoders
try:
    # Save in the same directory as the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    joblib.dump(model, os.path.join(script_dir, 'yield_predictor_model.pkl'))
    joblib.dump(le_area, os.path.join(script_dir, 'area_encoder.pkl'))
    joblib.dump(le_item, os.path.join(script_dir, 'item_encoder.pkl'))
    
    print(f"\nModel files saved in: {script_dir}")
    print("Files created:")
    print(f"- yield_predictor_model.pkl")
    print(f"- area_encoder.pkl") 
    print(f"- item_encoder.pkl")
    
except Exception as e:
    print(f"Error saving model files: {e}")

# Show some sample predictions
print(f"\nSample predictions:")
sample_data = X_test.head(5)
predictions = model.predict(sample_data)
actual_values = y_test.head(5).values

for i, (pred, actual) in enumerate(zip(predictions, actual_values)):
    print(f"Sample {i+1}: Predicted = {pred:.2f}, Actual = {actual:.2f}, Error = {abs(pred-actual):.2f}")

print(f"\nTraining completed! You can now run the Streamlit app.")