import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os
import json

def train_and_save_model():
    print("Loading California housing dataset...")
    california = fetch_california_housing()
    
    # Get feature names
    feature_names = california.feature_names
    if hasattr(feature_names, 'tolist'):
        feature_names = feature_names.tolist()
    else:
        feature_names = list(feature_names)
    
    df = pd.DataFrame(california.data, columns=feature_names)
    df['PRICE'] = california.target * 100000  # Convert to actual dollar amounts

    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    
    # Prepare data
    X = df.drop('PRICE', axis=1)
    y = df['PRICE']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the model
    print("\nTraining the model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print("\nModel Performance:")
    print(f"Root Mean Squared Error: ${rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Save the model
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, 'california_housing_model.pkl')
    with open(model_path, 'wb') as file:
        pickle.dump(model, file)
    
    # Save feature info
    feature_info = {
        'feature_names': feature_names,
        'feature_descriptions': [
            "Median income in block group (tens of thousands)",
            "Median house age in block group (years)",
            "Average number of rooms per household",
            "Average number of bedrooms per household",
            "Block group population",
            "Average number of household members",
            "Block group latitude",
            "Block group longitude"
        ]
    }
    
    with open(os.path.join(models_dir, 'feature_info.json'), 'w') as f:
        json.dump(feature_info, f, indent=4)
    
    print(f"\nModel saved to {model_path}")
    print("Feature information saved to models/feature_info.json")
    
    # Show feature importance
    coefficients = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', key=abs, ascending=False)
    
    print("\nFeature Importance (by coefficient magnitude):")
    print(coefficients)
    
    return model

if __name__ == "__main__":
    train_and_save_model()