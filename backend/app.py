from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
from io import BytesIO

app = Flask(__name__)
CORS(app)

# Load model
scaler = joblib.load('../models/scaler.pkl')
model = joblib.load('../models/xgboost_model.json')
explainer = shap.TreeExplainer(model)

AVERAGES = {
    'Pregnancies': 3.85, 'Glucose': 120.89, 'BloodPressure': 69.11,
    'SkinThickness': 20.54, 'Insulin': 79.80, 'BMI': 31.99,
    'DiabetesPedigreeFunction': 0.471, 'Age': 33.24
}

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    df_input = pd.DataFrame([data])
    input_scaled = scaler.transform(df_input)
    
    prediction = int(model.predict(input_scaled)[0])
    probability = float(model.predict_proba(input_scaled)[0][1])
    
    # SHAP values
    shap_values = explainer.shap_values(input_scaled)
    
    # Generate waterfall plot
    plt.rcParams.update({'figure.facecolor': '#000000', 'axes.facecolor': '#000000',
                         'text.color': 'white', 'axes.labelcolor': 'white',
                         'xtick.color': 'white', 'ytick.color': 'white'})
    
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    shap.waterfall_plot(shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=df_input.iloc[0].values,
        feature_names=df_input.columns.tolist()
    ), show=False)
    
    buf1 = BytesIO()
    plt.savefig(buf1, format='png', bbox_inches='tight', facecolor='#000000')
    buf1.seek(0)
    waterfall_img = base64.b64encode(buf1.read()).decode('utf-8')
    plt.close()
    
    # Generate comparison plot
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df_input.columns))
    width = 0.35
    
    your_values = df_input.iloc[0].values
    avg_values = [AVERAGES[col] for col in df_input.columns]
    
    ax2.bar(x - width/2, your_values, width, label='Your Value', color='#ff6b6b')
    ax2.bar(x + width/2, avg_values, width, label='Average', color='#4ecdc4')
    ax2.set_facecolor('#000000')
    fig2.patch.set_facecolor('#000000')
    ax2.grid(axis='y', alpha=0.3, color='gray')
    ax2.set_ylabel('Value', color='white')
    ax2.set_title('Your Health Metrics vs. Average', color='white')
    ax2.tick_params(colors='white')
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_input.columns, rotation=45, ha='right', color='white')
    ax2.legend(facecolor='#000000', labelcolor='white')
    
    buf2 = BytesIO()
    plt.savefig(buf2, format='png', bbox_inches='tight', facecolor='#000000')
    buf2.seek(0)
    comparison_img = base64.b64encode(buf2.read()).decode('utf-8')
    plt.close()
    
    return jsonify({
        'prediction': prediction,
        'probability': probability,
        'waterfall_plot': waterfall_img,
        'comparison_plot': comparison_img,
        'risk_level': 'High' if probability > 0.7 else 'Moderate' if probability > 0.3 else 'Low'
    })

if __name__ == '__main__':
    app.run(debug=False, port=5000)
