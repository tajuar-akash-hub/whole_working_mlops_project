"""
Flask API for Bangla Hate Speech Detection
Endpoints:
  POST /predict - Make predictions on Bangla text
"""

from flask import Flask, request, jsonify
from src.pipelines.bangla_prediction_pipeline import BanglaPredictionPipeline, BanglaCustomClass
from src.logger import logging

app = Flask(__name__)
prediction_pipeline = BanglaPredictionPipeline()

@app.route("/predict", methods=["POST"])
def predict_hate_speech():
    """
    Predict if given Bangla text is hate speech
    
    Expected JSON:
    {
        "text": "আপনার বাংলা টেক্সট এখানে"
    }
    
    Response:
    {
        "status": "success",
        "prediction": 0 or 1,
        "label": "Non-Hate" or "Hate Speech",
        "confidence": 0.95
    }
    """
    try:
        json_data = request.get_json()
        
        if not json_data or 'text' not in json_data:
            return jsonify({
                "status": "error",
                "message": "Missing 'text' field in JSON"
            }), 400
        
        text = json_data.get("text")
        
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

@app.route("/", methods=["GET"])
def home():
    """Home endpoint with API documentation"""
    return jsonify({
        "service": "Bangla Hate Speech Detection API",
        "version": "1.0",
        "endpoints": {
            "POST /predict": "Predict hate speech for Bangla text",
            "GET /health": "Health check",
            "GET /": "API documentation"
        },
        "example": {
            "method": "POST",
            "endpoint": "/predict",
            "body": {
                "text": "আপনার বাংলা টেক্সট এখানে"
            }
        }
    }), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
