"""
Metrics exporter for Prometheus
Tracks model performance, predictions, and system metrics
"""

from prometheus_client import Counter, Histogram, Gauge
from datetime import datetime
import time

# Prediction metrics
prediction_counter = Counter(
    'predictions_total',
    'Total number of predictions made',
    ['label', 'model_version']
)

prediction_latency = Histogram(
    'prediction_latency_seconds',
    'Time taken to make a prediction in seconds',
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
)

prediction_confidence = Histogram(
    'prediction_confidence',
    'Confidence score distribution of predictions',
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
)

# Hate speech metrics
hate_speech_count = Counter(
    'hate_speech_detections_total',
    'Total hate speech detections',
    ['confidence_level']
)

non_hate_count = Counter(
    'non_hate_detections_total',
    'Total non-hate detections',
    ['confidence_level']
)

# Model metrics
model_accuracy = Gauge(
    'model_accuracy',
    'Current model accuracy',
    ['model_version']
)

model_precision = Gauge(
    'model_precision',
    'Current model precision',
    ['model_version']
)

model_recall = Gauge(
    'model_recall',
    'Current model recall',
    ['model_version']
)

model_f1_score = Gauge(
    'model_f1_score',
    'Current model F1 score',
    ['model_version']
)

# Training metrics
training_time = Histogram(
    'training_time_seconds',
    'Time taken to train the model in seconds'
)

epoch_loss = Gauge(
    'epoch_loss',
    'Loss at end of epoch',
    ['epoch']
)

# API metrics
api_requests_total = Counter(
    'api_requests_total',
    'Total API requests',
    ['endpoint', 'method', 'status']
)

api_request_duration = Histogram(
    'api_request_duration_seconds',
    'API request duration in seconds',
    ['endpoint']
)

# System metrics
model_load_time = Histogram(
    'model_load_time_seconds',
    'Time to load model in seconds'
)

tokenizer_load_time = Histogram(
    'tokenizer_load_time_seconds',
    'Time to load tokenizer in seconds'
)


def record_prediction(label, confidence, latency, model_version='1.0'):
    """Record a prediction metric"""
    prediction_counter.labels(label=label, model_version=model_version).inc()
    prediction_latency.observe(latency)
    prediction_confidence.observe(confidence)
    
    confidence_level = 'high' if confidence > 0.8 else 'medium' if confidence > 0.5 else 'low'
    
    if label == 'Hate Speech':
        hate_speech_count.labels(confidence_level=confidence_level).inc()
    else:
        non_hate_count.labels(confidence_level=confidence_level).inc()


def record_model_metrics(accuracy, precision, recall, f1, model_version='1.0'):
    """Record model performance metrics"""
    model_accuracy.labels(model_version=model_version).set(accuracy)
    model_precision.labels(model_version=model_version).set(precision)
    model_recall.labels(model_version=model_version).set(recall)
    model_f1_score.labels(model_version=model_version).set(f1)


def record_api_request(endpoint, method, status, duration):
    """Record API request metrics"""
    api_requests_total.labels(endpoint=endpoint, method=method, status=status).inc()
    api_request_duration.labels(endpoint=endpoint).observe(duration)


def time_operation(operation_name):
    """Context manager to time operations"""
    class TimerContext:
        def __enter__(self):
            self.start = time.time()
            return self
        
        def __exit__(self, *args):
            duration = time.time() - self.start
            if 'model_load' in operation_name:
                model_load_time.observe(duration)
            elif 'tokenizer_load' in operation_name:
                tokenizer_load_time.observe(duration)
            elif 'training' in operation_name:
                training_time.observe(duration)
    
    return TimerContext()
