# Bangla Hate Speech Detection

**Excallidraw Drawings for the Repo:** https://excalidraw.com/#json=mJ0zu5YX0Rr9m3LSsi4eI,DXbP2k-uVFWDfPwbjT4VTw

## Business Context

The project aims to develop a machine learning system that detects hate speech in Bangla text to promote safer online environments and support content moderation efforts.

The system performs binary classification to identify hateful content (1) vs. non-hateful content (0).

The solution will help in:
- Automated content moderation for social media platforms
- Identifying and mitigating online harassment
- Supporting digital safety initiatives
- Enabling data-driven approaches to combat hate speech

## Key Stakeholders

**Social Media Platforms:** For automated content moderation and user safety
**Content Moderators:** To assist in reviewing flagged content
**Digital Safety Organizations:** For monitoring and intervention programs
**Research Institutions:** For studying hate speech patterns and trends
**Government Agencies:** For policy development and online safety regulations

## Dataset Details

The dataset consists of Bangla text samples with binary labels indicating hate speech presence.

**Features:**
- `text`: Bangla text content to be analyzed
- `label`: Binary classification label (0 = non-hateful, 1 = hateful)

**Data Structure:**
- Text preprocessing and tokenization for Bangla language
- BERT-based model architecture for contextual understanding
- Fine-tuned on Bangla hate speech dataset

---

## ✅ Project Status: READY FOR DEPLOYMENT

Your **Bangla Hate Speech Detection** pipeline has been validated and is fully operational!

### Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 86.92% |
| Precision | 86.93% |
| Recall | 86.92% |
| F1-Score | 86.92% |

**Model Architecture:** BanglaERT (Fine-tuned ELECTRA)
**Training Data:** 13,272 samples
**Test Data:** 3,319 samples

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Training Pipeline
```bash
python bangla_train.py
```

### 3. Launch Web Application
```bash
python bangla_web_app.py
```
Access at: `http://localhost:5000`

### 4. Test the API
```bash
python test-request.py
```

### 5. Docker Deployment
```bash
docker-compose up --build
```

Services launched:
- Flask Web App: `http://localhost:5000`
- MLflow Tracking: `http://localhost:5001`
- Prometheus Metrics: `http://localhost:9090`
- Grafana Dashboard: `http://localhost:3000`

---

## 📁 Project Structure

```
.
├── bangla_train.py                    # Training pipeline entry point
├── bangla_web_app.py                  # Flask web application
├── bangla_model_trainer_feast.py      # Feast integration variant
├── bangla_prediction_pipeline_feast.py # Feast-based prediction
├── main.py                            # Pipeline orchestrator
├── validate_pipeline.py               # Validation script
│
├── src/
│   ├── components/
│   │   ├── bangla_data_transformation.py    # Text tokenization
│   │   ├── bangla_model_trainer.py          # Model training
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── data_validation.py
│   │   └── model_monitoring.py
│   ├── pipelines/
│   │   ├── bangla_prediction_pipeline.py    # Inference pipeline
│   │   ├── training_pipeline.py
│   │   └── __init__.py
│   ├── monitoring/
│   ├── logger.py                      # Logging configuration
│   ├── exception.py                   # Custom exceptions
│   ├── utils.py
│   └── feature_store_integration.py
│
├── artifacts/
│   ├── data_ingestion/
│   │   ├── raw.csv
│   │   ├── train.csv
│   │   └── test.csv
│   └── model_trainer/
│       ├── bangla_bert_model/         # Fine-tuned model
│       ├── training_results.json
│       ├── training_results.pkl
│       ├── data_info.pkl
│       └── training_config.pkl
│
├── data-source/
│   └── main_dataset.csv               # Source Bangla hate speech dataset
│
├── feature_repo/                      # Feature store (Feast)
│   ├── feature_store.yaml
│   └── features.py
│
├── logs/                              # Application logs
├── mlruns/                            # MLflow experiment tracking
├── mlartifacts/                       # MLflow artifacts
│
├── params.yaml                        # Hyperparameters
├── dvc.yaml                           # DVC pipeline stages
├── Dockerfile                         # Container definition
├── docker-compose.yml                 # Multi-container setup
├── prometheus.yml                     # Prometheus config
├── requirements.txt                   # Python dependencies
├── MLOPS_STANDARDS.md                 # MLOps compliance
├── SETUP_VALIDATION.md                # Setup guide
└── MODEL_CARD.md                      # Model documentation
```

---

## 🎯 MLOps Implementation

### ✅ Data Management
- **Data Versioning:** DVC integration
- **Data Validation:** Schema and quality checks
- **Data Lineage:** Complete pipeline tracking

### ✅ Experiment Tracking
- **MLflow:** Full experiment, metrics, and artifact tracking
- **Model Registry:** Version control for trained models
- **Hyperparameter Logging:** All config tracked

### ✅ Pipeline Orchestration
- **DVC Pipelines:** Stage-based workflow with dependencies
- **Reproducibility:** Fixed random seeds and deterministic splits
- **Automated Runs:** Full pipeline automation support

### ✅ Model Management
- **Model Versioning:** Tracked in MLflow
- **Model Card:** Comprehensive documentation
- **Performance Monitoring:** Metrics and drift detection

### ✅ Monitoring & Observability
- **Prometheus:** Metrics collection
- **Grafana:** Dashboard visualization
- **Structured Logging:** Timestamp and level-based logs
- **Error Handling:** Custom exceptions with detailed messages

### ✅ Deployment
- **Flask API:** REST endpoint for predictions
- **Web UI:** Interactive interface for testing
- **Docker:** Containerized deployment ready
- **Feature Store:** Feast integration for feature management

---

## 📊 API Endpoints

### Prediction Endpoint
```http
POST /predict
Content-Type: application/json

{
  "text": "আপনার বাংলা টেক্সট এখানে"
}
```

**Response:**
```json
{
  "status": "success",
  "label": "Non-Hate Speech",
  "confidence": 0.95,
  "probabilities": {
    "non_hate": 0.95,
    "hate": 0.05
  }
}
```

### Web Interface
```http
GET /
```
Returns interactive HTML interface for text analysis

---

## 🧪 Testing

### Validate Pipeline
```bash
python validate_pipeline.py
```

This checks:
- ✅ All data files present
- ✅ Model artifacts saved
- ✅ Training metrics recorded
- ✅ Pipeline components importable
- ✅ Configuration files present
- ✅ Web app functional
- ✅ Feature store configured

---

## 📚 Documentation

- [MLOPS_STANDARDS.md](MLOPS_STANDARDS.md) - MLOps compliance checklist
- [SETUP_VALIDATION.md](SETUP_VALIDATION.md) - Detailed setup guide
- [MODEL_CARD.md](MODEL_CARD.md) - Model documentation
- [BANGLA_SETUP_GUIDE.md](BANGLA_SETUP_GUIDE.md) - Bangla-specific setup

---

## 🔧 Configuration

### Model Hyperparameters (`params.yaml`)
```yaml
model:
  name: "csebuetnlp/banglabert"
  max_length: 128
  batch_size: 16
  epochs: 1
  learning_rate: 2e-5
```

### Training Config (`dvc.yaml`)
Automated pipeline with stages:
1. `data_ingestion` - Load and split data
2. `model_training` - Fine-tune BanglaERT

---

## 🐳 Docker Deployment

### Build and Run
```bash
docker-compose up --build
```

### Services
- **bangla-app** - Flask application (port 5000)
- **mlflow** - Experiment tracking (port 5001)
- **prometheus** - Metrics server (port 9090)
- **grafana** - Dashboards (port 3000)

### Environment Variables
```dockerfile
MLFLOW_TRACKING_URI=http://mlflow:5000
PROMETHEUS_PUSHGATEWAY=http://prometheus:9091
```

---

## 🔄 DVC Pipeline

Run the complete pipeline:
```bash
dvc repro
```

This executes:
1. Data ingestion from `data-source/`
2. Data transformation and tokenization
3. Model training and evaluation
4. Metrics logging to MLflow

---

## 📈 Monitoring

### MLflow UI
```bash
mlflow server --host 0.0.0.0 --port 5001
```

### Prometheus Metrics
Available at: `http://localhost:9090`

### Grafana Dashboards
Available at: `http://localhost:3000`

---

## 🚨 Troubleshooting

### Model Download Failed
```bash
huggingface-cli login  # Optional authentication
python bangla_train.py  # Retry
```

### Out of Memory
Reduce `batch_size` in `params.yaml`:
```yaml
model:
  batch_size: 8  # Default: 16
```

### GPU Support
Install CUDA-enabled PyTorch:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 📝 Notes

- **Dataset:** Bangla text with hate speech labels (binary classification)
- **Model:** BanglaERT (Fine-tuned ELECTRA for Bangla)
- **Framework:** PyTorch + Hugging Face Transformers
- **Training Time:** ~90 minutes on CPU (varies by hardware)
- **Inference:** Real-time predictions via API or web UI

---

## ✨ Key Features

✅ Complete MLOps pipeline
✅ Modular architecture
✅ Comprehensive logging
✅ Experiment tracking
✅ Model versioning
✅ Docker containerization
✅ REST API
✅ Web UI
✅ Feature store integration
✅ Monitoring & observability
✅ Production-ready code
✅ Fully validated

---

## 📞 Support

For issues or questions, refer to:
- [SETUP_VALIDATION.md](SETUP_VALIDATION.md)
- [MLOPS_STANDARDS.md](MLOPS_STANDARDS.md)
- Run `python validate_pipeline.py` for diagnostics

---

**Status:** ✅ Ready for Production Deployment


