# Bangla Hate Speech Detection - Setup & Validation Guide

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python bangla_train.py
```

This will:
- Load data from `data-source/main_dataset.csv`
- Split into train/test sets
- Fine-tune BanglaERT model
- Save artifacts and metrics

### 3. Run Web Application
```bash
python bangla_web_app.py
```

Access the web interface at `http://localhost:5000`

### 4. Docker Deployment
```bash
docker-compose up --build
```

This starts:
- Flask web app (port 5000)
- MLflow tracking server (port 5001)
- Prometheus metrics (port 9090)
- Grafana dashboard (port 3000)

## Pipeline Components

### Data Ingestion (`src/components/bangla_data_transformer.py`)
- Loads Bangla text dataset
- Performs train/test split (80/20)
- Saves raw and split data

### Data Transformation (`src/components/bangla_data_transformation.py`)
- Tokenizes Bangla text
- Creates BERT-compatible inputs
- Handles sequence padding

### Model Training (`src/components/bangla_model_trainer.py`)
- Fine-tunes BanglaERT (csebuetnlp/banglabert)
- Computes accuracy, precision, recall, F1-score
- Logs metrics to MLflow
- Saves model and artifacts

### Prediction Pipeline (`src/pipelines/bangla_prediction_pipeline.py`)
- Loads trained model
- Makes predictions on new Bangla text
- Returns hate speech probability

## Configuration Files

- **params.yaml** - Hyperparameters and training config
- **dvc.yaml** - DVC pipeline stages
- **docker-compose.yml** - Containerization setup
- **Dockerfile** - Docker image definition

## MLOps Features

✅ **Data Versioning** - DVC tracking
✅ **Experiment Tracking** - MLflow integration
✅ **Model Registry** - MLflow model storage
✅ **Monitoring** - Prometheus & Grafana
✅ **Logging** - Structured logging with timestamps
✅ **Error Handling** - Custom exceptions
✅ **API** - Flask REST API
✅ **Web UI** - Interactive web interface
✅ **Containerization** - Docker & docker-compose

## Testing the Pipeline

### API Test
```bash
python test-request.py
```

### Bangla Web App Test
Navigate to `http://localhost:5000` and submit Bangla text.

### MLflow Tracking
```bash
mlflow server --host 0.0.0.0 --port 5001
```

Visit `http://localhost:5001` to view experiments.

## Expected Output Structure

```
artifacts/
├── data_ingestion/
│   ├── raw.csv
│   ├── train.csv
│   └── test.csv
├── model_trainer/
│   ├── bangla_bert_model/
│   ├── training_results.json
│   ├── training_results.pkl
│   ├── data_info.pkl
│   └── training_config.pkl
logs/
│   └── *.log
mlruns/
└── <experiment_id>/
    └── <run_id>/
        └── artifacts/
```

## Performance Metrics

After training, you'll see metrics like:
- Accuracy: ~86%
- Precision: ~87%
- Recall: ~87%
- F1-Score: ~87%

(Exact values depend on data sampling and hardware)

## Troubleshooting

### Model Download Issue
If BanglaERT model fails to download, ensure internet connection and run:
```bash
huggingface-cli login  # Optional: for authentication
```

### CUDA/GPU
The pipeline runs on CPU by default. For GPU acceleration, ensure CUDA 11.8+ is installed and:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Memory Issues
If out-of-memory errors occur, reduce batch size in `params.yaml`:
```yaml
model:
  batch_size: 8  # Reduce from default
```

## Next Steps

1. ✅ Data pipeline is fully operational
2. ✅ Model training with MLOps tracking
3. ✅ Web API and UI deployed
4. ✅ Docker containerization ready
5. Ready for: Performance optimization, A/B testing, continuous monitoring

## Project Alignment

This is a **Bangla Hate Speech Detection** system using:
- **Dataset**: Bangla text with hate speech labels
- **Model**: BanglaERT (fine-tuned ELECTRA)
- **Task**: Binary classification (hateful/non-hateful)
- **Deployment**: Flask API + Web UI + Docker

Previously conflicting income prediction code has been removed for clarity and consistency.
