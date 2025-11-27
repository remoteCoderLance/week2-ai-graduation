from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained models
rf_model = joblib.load('../models/random_forest_pollution.pkl')
cluster_model = joblib.load('../models/urban_clusters.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_pollution():
    data = request.json
    
    features = np.array([[
        data['temperature'],
        data['humidity'],
        data['wind_speed'],
        data['traffic_volume'],
        data['industrial_activity'],
        data['day_of_year'],
        data['month'],
        data['day_of_week'],
        data['is_weekend']
    ]])
    
    prediction = rf_model.predict(features)[0]
    
    # Air quality categories
    if prediction <= 12:
        category = "Good"
        color = "green"
    elif prediction <= 35.4:
        category = "Moderate"
        color = "yellow"
    elif prediction <= 55.4:
        category = "Unhealthy for Sensitive Groups"
        color = "orange"
    else:
        category = "Unhealthy"
        color = "red"
    
    return jsonify({
        'prediction': round(prediction, 2),
        'category': category,
        'color': color
    })

@app.route('/cluster', methods=['POST'])
def cluster_zone():
    data = request.json
    
    features = np.array([[
        data['population_density'],
        data['industrial_zones'],
        data['green_spaces'],
        data['traffic_intensity'],
        data['public_transit_access']
    ]])
    
    cluster = cluster_model.predict(features)[0]
    cluster_names = {
        0: "Low Pollution - Residential",
        1: "Moderate Pollution - Mixed Use", 
        2: "High Pollution - Industrial",
        3: "Critical - High Traffic"
    }
    
    return jsonify({
        'cluster': int(cluster),
        'zone_type': cluster_names[cluster],
        'recommendations': generate_recommendations(cluster)
    })

def generate_recommendations(cluster):
    recommendations = {
        0: ["Maintain green spaces", "Promote walking/cycling"],
        1: ["Improve public transit", "Add urban greenery"],
        2: ["Strict emission controls", "Industrial zone planning"],
        3: ["Traffic optimization", "Congestion pricing", "Public transit expansion"]
    }
    return recommendations.get(cluster, [])