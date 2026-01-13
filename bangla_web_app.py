"""
Simple Flask Web App for Bangla Hate Speech Detection
Provides both REST API and HTML web interface
"""

from flask import Flask, request, jsonify, render_template_string
from src.pipelines.bangla_prediction_pipeline import BanglaPredictionPipeline, BanglaCustomClass
from src.logger import logging
from src.monitoring.metrics import record_prediction, record_api_request
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
import time

app = Flask(__name__)
prediction_pipeline = BanglaPredictionPipeline()

# HTML Template for web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Bangla Hate Speech Detection</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        
        .container {
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            padding: 40px;
            max-width: 600px;
            width: 100%;
        }
        
        h1 {
            color: #333;
            margin-bottom: 10px;
            text-align: center;
        }
        
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 14px;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        label {
            display: block;
            margin-bottom: 8px;
            color: #333;
            font-weight: 500;
        }
        
        textarea {
            width: 100%;
            padding: 12px;
            border: 2px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
            font-family: inherit;
            resize: vertical;
            min-height: 100px;
            transition: border-color 0.3s;
        }
        
        textarea:focus {
            outline: none;
            border-color: #667eea;
        }
        
        button {
            width: 100%;
            padding: 12px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s;
        }
        
        button:hover {
            transform: translateY(-2px);
        }
        
        button:active {
            transform: translateY(0);
        }
        
        .result {
            margin-top: 30px;
            padding: 20px;
            border-radius: 5px;
            display: none;
        }
        
        .result.show {
            display: block;
        }
        
        .result.hate {
            background: #fee;
            border-left: 4px solid #d32f2f;
        }
        
        .result.non-hate {
            background: #efe;
            border-left: 4px solid #388e3c;
        }
        
        .result-label {
            font-size: 18px;
            font-weight: 600;
            margin-bottom: 10px;
        }
        
        .result-confidence {
            font-size: 14px;
            color: #666;
        }
        
        .result-confidence strong {
            color: #333;
        }
        
        .error {
            background: #fee;
            color: #d32f2f;
            padding: 12px;
            border-radius: 5px;
            margin-top: 20px;
            display: none;
        }
        
        .error.show {
            display: block;
        }
        
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
        }
        
        .loading.show {
            display: block;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 30px;
            height: 30px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚨 Bangla Hate Speech Detector</h1>
        <p class="subtitle">Check if Bangla text contains hate speech</p>
        
        <form id="predictionForm">
            <div class="form-group">
                <label for="banglaText">Enter Bangla Text:</label>
                <textarea 
                    id="banglaText" 
                    placeholder="আপনার বাংলা টেক্সট এখানে লিখুন..."
                    required></textarea>
            </div>
            <button type="submit">Analyze Text</button>
        </form>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Analyzing...</p>
        </div>
        
        <div class="result" id="result">
            <div class="result-label" id="resultLabel"></div>
            <div class="result-confidence">
                Confidence: <strong id="confidence"></strong>
            </div>
        </div>
        
        <div class="error" id="error"></div>
    </div>
    
    <script>
        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const text = document.getElementById('banglaText').value;
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');
            const error = document.getElementById('error');
            
            // Reset UI
            loading.classList.add('show');
            result.classList.remove('show');
            error.classList.remove('show');
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ text: text })
                });
                
                const data = await response.json();
                loading.classList.remove('show');
                
                if (data.status === 'success') {
                    const isHate = data.label === 'Hate Speech';
                    result.classList.add('show');
                    result.classList.toggle('hate', isHate);
                    result.classList.toggle('non-hate', !isHate);
                    
                    document.getElementById('resultLabel').textContent = 
                        isHate ? '⚠️ Hate Speech Detected' : '✅ Non-Hate Speech';
                    document.getElementById('confidence').textContent = 
                        (data.confidence * 100).toFixed(2) + '%';
                } else {
                    throw new Error(data.message);
                }
            } catch (err) {
                loading.classList.remove('show');
                error.classList.add('show');
                error.textContent = '❌ Error: ' + err.message;
            }
        });
    </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def index():
    """Serve web interface"""
    return render_template_string(HTML_TEMPLATE)

@app.route("/predict", methods=["POST"])
def predict_hate_speech():
    """
    API endpoint for hate speech prediction
    Expects JSON: {"text": "Bangla text here"}
    """
    try:
        json_data = request.get_json()
        
        if not json_data or 'text' not in json_data:
            return jsonify({
                "status": "error",
                "message": "Missing 'text' field in JSON"
            }), 400
        
        text = json_data.get("text").strip()
        
        if not text:
            return jsonify({
                "status": "error",
                "message": "Text cannot be empty"
            }), 400
        
        # Make prediction
        custom_data = BanglaCustomClass(text=text)
        result = prediction_pipeline.predict(custom_data.get_data())
        
        return jsonify({
            "status": "success",
            "text": text,
            "prediction": result['prediction'],
            "label": result['label'],
            "confidence": round(result['confidence'], 4)
        }), 200
    
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "Bangla Hate Speech Detection API"
    }), 200

@app.route("/metrics", methods=["GET"])
def metrics():
    """Prometheus metrics endpoint"""
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

if __name__ == "__main__":
    print("="*60)
    print("🚀 Bangla Hate Speech Detection Web App")
    print("="*60)
    print("\n📌 Open your browser and go to:")
    print("   http://localhost:5000")
    print("\n📊 API Endpoint:")
    print("   POST http://localhost:5000/predict")
    print("\n📈 Metrics:")
    print("   GET http://localhost:5000/metrics")
    print("\n📊 Prometheus:")
    print("   http://localhost:9090")
    print("\n📈 Grafana:")
    print("   http://localhost:3000")
    print("="*60)
    
    app.run(host="0.0.0.0", port=5000, debug=True)
