# Bangla Hate Speech Detection - Setup & Training Guide

## Project Overview
This project adapts the modular MLOps pipeline for **Bangla Hate Speech Detection** using **BanglaERT** (a BERT model pre-trained on Bangla text).

### Dataset
- **File**: `data-source/main_dataset.csv`
- **Size**: 20,367 samples
- **Columns**: `text` (Bangla text), `label` (0=non-hate, 1=hate speech)
- **Train/Test Split**: 80/20

---

## Installation Steps

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

This installs:
- `torch` - Deep learning framework
- `transformers` - BanglaERT model
- `datasets` - Dataset utilities
- `mlflow` - Experiment tracking
- `flask` - API server

### 2. Verify Installation
```bash
python -c "import torch; print(f'PyTorch installed: {torch.__version__}')"
python -c "from transformers import AutoTokenizer; print('Transformers installed')"
```

---

## Project Structure

```
src/components/
├── data_ingestion.py              # Modified to read main_dataset.csv
├── bangla_data_transformation.py  # NEW: Tokenization for BanglaERT
├── bangla_model_trainer.py        # NEW: Fine-tuning logic

src/pipelines/
├── bangla_prediction_pipeline.py  # NEW: Inference pipeline

bangla_train.py                    # NEW: Training script
bangla_app.py                      # NEW: Flask API for predictions
```

---

## Training the Model

### Option 1: Run Full Training Pipeline
```bash
python bangla_train.py
```

This will:
1. **Ingest data** from `data-source/main_dataset.csv`
2. **Tokenize** Bangla text using BanglaERT tokenizer
3. **Fine-tune** BanglaERT for 3 epochs
4. **Evaluate** on test set and save best model
5. **Log metrics** to MLflow

### Expected Output
```
============================================================
BANGLA HATE SPEECH DETECTION - TRAINING PIPELINE
============================================================

[STEP 1] Data Ingestion...
✓ Data ingested successfully
  Train: artifacts/data_ingestion/train.csv
  Test:  artifacts/data_ingestion/test.csv

[STEP 2] Data Transformation (Tokenization)...
✓ Data transformation completed
  Train samples: 16293
  Test samples: 4074

[STEP 3] Fine-tuning BanglaERT Model...
⚠️  This may take a while on CPU (typically 30 mins - 2 hours)

============================================================
TRAINING COMPLETED SUCCESSFULLY!
============================================================

Final Metrics:
  Accuracy:  0.XXXX
  Precision: 0.XXXX
  Recall:    0.XXXX
  F1-Score:  0.XXXX

Model saved at: artifacts/model_trainer/bangla_bert_model
============================================================
```

### Option 2: Step-by-Step Manual Training
```python
from src.components.data_ingestion import DataIngestion
from src.components.bangla_data_transformation import BanglaDataTransformation
from src.components.bangla_model_trainer import BanglaModelTrainer

# Step 1: Ingest data
data_ingestion = DataIngestion()
train_path, test_path = data_ingestion.initiate_data_ingestion()

# Step 2: Transform (tokenize)
data_transform = BanglaDataTransformation()
train_data, test_data, tokenizer = data_transform.initiate_data_transformation(train_path, test_path)

# Step 3: Train model
trainer = BanglaModelTrainer()
metrics = trainer.initiate_model_trainer(train_data, test_data)
```

---

## Using the Trained Model

### Option 1: Python Script
```python
from src.pipelines.bangla_prediction_pipeline import BanglaPredictionPipeline, BanglaCustomClass

# Create pipeline
pipeline = BanglaPredictionPipeline()

# Make prediction
text = "আপনার বাংলা টেক্সট এখানে"
custom_data = BanglaCustomClass(text=text)
result = pipeline.predict(custom_data.get_data())

print(result)
# Output: {'prediction': 1, 'label': 'Hate Speech', 'confidence': 0.95}
```

### Option 2: REST API
```bash
# Start the Flask API
python bangla_app.py
```

Then make predictions via HTTP:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "আপনার বাংলা টেক্সট এখানে"}'
```

**Response:**
```json
{
  "status": "success",
  "text": "আপনার বাংলা টেক্সট এখানে",
  "prediction": 1,
  "label": "Hate Speech",
  "confidence": 0.95
}
```

### API Endpoints
- `POST /predict` - Make predictions
- `GET /health` - Health check
- `GET /` - API documentation

---

## CPU Fine-tuning Notes

### Training Time Expectations
| Dataset Size | Batch Size | Device | Time per Epoch |
|---|---|---|---|
| 20K samples | 16 | CPU | 15-20 mins |
| 20K samples | 16 | GPU | 2-3 mins |

**Total Training Time (3 epochs on CPU)**: ~1-2 hours

### Optimization Tips for CPU

1. **Reduce batch size** (currently 16):
   ```python
   # In bangla_model_trainer.py, line ~160
   batch_size = 8  # Reduce from 16 to 8 if RAM is limited
   ```

2. **Reduce number of epochs**:
   ```python
   num_epochs = 2  # Reduce from 3 to 2 for faster training
   ```

3. **Use gradient accumulation** (skip fine-tuning, use it for inference only):
   - Fine-tune on Google Colab (free GPU): 5-10 minutes
   - Use trained model locally for predictions (CPU): fast inference

4. **Monitor system resources**:
   ```bash
   # On Windows PowerShell
   Get-Process | where {$_.ProcessName -match "python"} | select ProcessName, @{Name="Memory(MB)";Expression={[math]::Round($_.WorkingSet/1MB)}}
   ```

---

## Model Architecture

**BanglaERT Details:**
- **Model**: csebuetnlp/banglabert
- **Pre-training**: General Bangla corpus
- **Vocabulary**: 32K tokens
- **Parameters**: ~110M
- **Fine-tuned Task**: Binary classification (hate vs non-hate)

**Model Output:**
- Class 0: Non-Hate Speech
- Class 1: Hate Speech

---

## Tracking Experiments with MLflow

### View Training Experiments
```bash
# Start MLflow UI
mlflow ui

# Then visit http://localhost:5000
```

This shows:
- Training/test metrics
- Hyperparameters used
- Model artifacts saved
- Run duration and timestamp

---

## Troubleshooting

### Issue: Out of Memory
**Solution**: Reduce batch size
```python
batch_size = 8  # instead of 16
```

### Issue: Model not found for prediction
**Solution**: Ensure you ran the training script first
```bash
python bangla_train.py  # Train first, then predict
```

### Issue: Tokenizer not found
**Solution**: The tokenizer is downloaded automatically on first run. Ensure internet connection is available during training.

### Issue: CUDA/GPU errors
**Solution**: The code automatically falls back to CPU:
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

## Next Steps

1. **Run training**: `python bangla_train.py`
2. **Start API**: `python bangla_app.py`
3. **Make predictions** via REST API or Python script
4. **Monitor** training via MLflow UI
5. **Deploy** to production (e.g., Docker, AWS, GCP)

---

## References

- [BanglaERT Paper](https://github.com/csebuetnlp/banglabert)
- [Transformers Documentation](https://huggingface.co/docs/transformers/)
- [PyTorch Documentation](https://pytorch.org/docs/)

---
