# Feast Integration Guide

## Overview

Feast (Feature Store) has been integrated into the Bangla hate speech detection project for:

1. **Feature Versioning & Reproducibility**: All tokenized features are stored with timestamps
2. **Prediction Caching**: Avoid re-tokenizing duplicate texts
3. **Monitoring & Data Drift**: Track prediction distribution over time
4. **Scalability**: Ready for distributed training and serving

## Installation

Feast dependencies are already added to `requirements.txt`:

```bash
pip install feast>=0.32.0 pyarrow>=14.0.0
```

## Architecture

### Storage Components

- **Offline Store**: Parquet files (local file system)
- **Online Store**: SQLite (for low-latency feature retrieval)
- **Registry**: SQLite database tracking feature definitions

### Feature Definitions

Located in `feature_repo/features.py`:

1. **tokenized_features** - BanglaERT tokenized text inputs
2. **embedding_features** - Model hidden states and embeddings  
3. **prediction_cache** - Cached predictions for monitoring

### Entities

- **text_id**: Unique identifier for input texts
- **prediction_id**: Unique identifier for predictions

## Usage

### In Training (bangla_model_trainer_feast.py)

```python
from src.feature_store_integration import initialize_feature_store

# Initialize feature store
feature_store = initialize_feature_store()

# Store tokenized features
feature_store.store_tokenized_features(
    text_ids=train_text_ids,
    input_ids_list=train_encodings['input_ids'].tolist(),
    attention_masks=train_encodings['attention_mask'].tolist(),
    texts=list(train_data)
)

# Get statistics
stats = feature_store.get_feature_statistics()
print(f"Stored {stats['tokenized_features']} features")
```

### In Prediction (bangla_prediction_pipeline_feast.py)

```python
from bangla_prediction_pipeline_feast import BanglaPredictionPipelineFeast

# Initialize pipeline with Feast
pipeline = BanglaPredictionPipelineFeast(
    model_dir="artifacts/model_trainer/bangla_bert_model"
)

# Make prediction (automatically caches result)
result = pipeline.predict("আপনার বাংলা পাঠ্য")

# Retrieve feature store stats
stats = pipeline.get_feature_store_stats()
```

## Feature Store Files

```
feature_repo/
├── feature_store.yaml          # Configuration (sqlite offline store)
├── features.py                 # Feature definitions (3 feature views)
├── __init__.py                 # Python package marker
├── README.md                   # Detailed documentation
├── registry.db                 # Feast registry (auto-created)
├── online_store.db            # SQLite online store (auto-created)
└── data/                       # Feature data
    ├── tokenized_features.parquet     # Tokenized text inputs
    ├── embeddings.parquet             # Model embeddings
    └── prediction_cache.parquet       # Cached predictions
```

## Commands

### Apply Feature Store Configuration

```bash
cd feature_repo
feast apply
```

### Materialize Features (Offline → Online)

```bash
cd feature_repo
feast materialize-incremental $(date +%Y-%m-%d)
```

### List Features

```bash
cd feature_repo
feast feature-views list
```

### View Registry

```bash
cd feature_repo
feast registry-dump
```

## Integration with MLflow

Features are automatically logged to MLflow during training:

```
mlruns/
└── <experiment_id>/
    └── <run_id>/
        └── feature_store_stats.json    # Feature store metrics
```

## Integration with Prometheus

Prediction cache feeds into Prometheus monitoring:

- `prediction_counter`: Total predictions by label
- `hate_speech_detections_total`: Hate speech count
- Prediction latency histogram

## Performance Characteristics

| Metric | Value |
|--------|-------|
| Tokenized Features TTL | 30 days |
| Prediction Cache TTL | 7 days |
| Storage Format | Parquet (columnar) |
| Online Store | SQLite (embedded) |
| Registry | SQLite (embedded) |

## Benefits for MLOps

1. **Feature Versioning**: All features timestamped and versioned
2. **Reproducibility**: Exact tokenization stored for any model version
3. **Monitoring**: Detect input data distribution changes
4. **Scalability**: Switch to remote stores (Redis, PostgreSQL) without code changes
5. **Collaboration**: Centralized feature catalog for team use

## Next Steps

1. **Train Model with Feast**:
   ```bash
   python bangla_train.py
   ```

2. **Make Predictions**:
   ```python
   from bangla_prediction_pipeline_feast import predict_bangla_text
   result = predict_bangla_text("আপনার বাংলা পাঠ্য")
   ```

3. **Monitor Features**:
   ```python
   pipeline.get_feature_store_stats()
   # Returns: tokenized_features count, embeddings count, cached predictions, storage size
   ```

## Troubleshooting

### "Feature store not available" warning

This is normal if Feast dependencies aren't fully initialized. The system falls back gracefully.

**Fix**:
```bash
pip install feast>=0.32.0 pyarrow>=14.0.0
feast apply --repo-path feature_repo
```

### Registry.db permission errors

Ensure write permissions on `feature_repo/` directory:

```bash
chmod -R 755 feature_repo/
```

### Parquet file errors

Clear feature data and reinitialize:

```bash
rm -rf feature_repo/data/
mkdir feature_repo/data
```

## Advanced Configuration

### Using Remote Online Store (PostgreSQL)

Edit `feature_repo/feature_store.yaml`:

```yaml
online_store:
  type: postgres
  host: localhost
  port: 5432
  database: feast
  user: feast
  password: password
```

### Using Remote Offline Store (S3)

Edit `feature_repo/feature_store.yaml`:

```yaml
offline_store:
  type: s3
  data_source: s3://my-bucket/features/
  region: us-east-1
```

## References

- [Feast Documentation](https://docs.feast.dev/)
- [Feast Python SDK](https://rtd.feast.dev/)
- Integration: Training (`bangla_model_trainer_feast.py`), Prediction (`bangla_prediction_pipeline_feast.py`)
