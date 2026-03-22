from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load model and encoders
model = pickle.load(open('aqi_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
le_city = pickle.load(open('le_city.pkl', 'rb'))
le_season = pickle.load(open('le_season.pkl', 'rb'))

def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "#2ecc71"
    elif aqi <= 100:
        return "Satisfactory", "#a8e063"
    elif aqi <= 200:
        return "Moderate", "#f39c12"
    elif aqi <= 300:
        return "Poor", "#e67e22"
    elif aqi <= 400:
        return "Very Poor", "#e74c3c"
    else:
        return "Severe", "#8e44ad"

@app.route('/')
def index():
    cities = list(le_city.classes_)
    seasons = list(le_season.classes_)
    return render_template('index.html', cities=cities, seasons=seasons)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        city_encoded = le_city.transform([data['city']])[0]
        season_encoded = le_season.transform([data['season']])[0]

        features = np.array([[
            int(data['hour']),
            int(data['is_weekend']),
            season_encoded,
            city_encoded,
            float(data['temperature']),
            float(data['humidity']),
            float(data['wind_speed']),
            float(data['visibility'])
        ]])

        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        prediction = max(0, min(500, round(float(prediction), 1)))

        category, color = get_aqi_category(prediction)

        return jsonify({
            'aqi': prediction,
            'category': category,
            'color': color
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
