from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
import os
import json

app = Flask(__name__)

# Load the model and feature info
def load_model():
    try:
        # Try loading from models folder
        model_path = os.path.join('models', 'california_housing_model.pkl')
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        print("Model loaded successfully from models/ folder")
        return model
    except FileNotFoundError:
        try:
            # Fallback: try loading from root directory
            model_path = 'california_housing_model.pkl'
            with open(model_path, 'rb') as file:
                model = pickle.load(file)
            print("Model loaded successfully from root directory")
            return model
        except FileNotFoundError:
            print("Model file not found. Please train the model first.")
            return None

def load_feature_info():
    try:
        feature_path = os.path.join('models', 'feature_info.json')
        with open(feature_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        try:
            feature_path = 'feature_info.json'
            with open(feature_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print("Feature info not found. Using default features.")
            return {
                'feature_names': ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude'],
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

# Load model and feature info
model = load_model()
feature_info = load_feature_info()

@app.route('/')
def home():
    return render_template('index.html', features=feature_info)

@app.route('/api/features')
def get_features():
    return jsonify(feature_info)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Extract features in correct order
        features = np.array([
            data['MedInc'],
            data['HouseAge'],
            data['AveRooms'],
            data['AveBedrms'],
            data['Population'],
            data['AveOccup'],
            data['Latitude'],
            data['Longitude']
        ]).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'formatted_prediction': f'${prediction:,.2f}',
            'features': data
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)