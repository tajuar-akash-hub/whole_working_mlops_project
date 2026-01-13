"""
Feast Feature Store Integration Documentation and Usage Guide

## Quick Start

1. **Initialize Feature Store:**
   feast apply

2. **Materialize Features:**
   feast materialize-incremental $(date +%Y-%m-%d)

3. **Use in Training:**
   from src.feature_store_integration import initialize_feature_store
   fs = initialize_feature_store()
   fs.store_tokenized_features(text_ids, input_ids, attention_masks, texts)

4. **Use in Predictions:**
   from bangla_prediction_pipeline_feast import BanglaPredictionPipelineFeast
   pipeline = BanglaPredictionPipelineFeast(model_dir="artifacts/model_trainer/bangla_bert_model")
   prediction = pipeline.predict("আপনার বাংলা পাঠ্য")

## Features

- **tokenized_features**: BanglaERT tokenized text inputs (input_ids, attention_mask)
- **embedding_features**: Model embeddings and hidden states
- **prediction_cache**: Cached predictions for reuse and monitoring

## Data Schema

### Entity: text_id
- Unique identifier for input texts
- Used for feature lookups and caching

### Entity: prediction_id
- Unique identifier for predictions
- Used for monitoring and performance tracking

## Stored Features

1. **input_ids**: Tokenized text representation (list of integers)
2. **attention_mask**: Attention mask for transformer (list of 0s and 1s)
3. **embedding**: Model hidden states / embeddings
4. **prediction**: Binary prediction (0 or 1)
5. **confidence_score**: Model confidence (0.0 to 1.0)
6. **predicted_label**: Human-readable label (hate_speech or non_hate_speech)

## Storage Backends

- **Offline Store**: Local file system (parquet format)
- **Online Store**: SQLite (for low-latency feature retrieval)
- **Registry**: Local SQLite database (registry.db)

## File Structure

```
feature_repo/
├── feature_store.yaml          # Feast configuration
├── features.py                 # Feature definitions
├── __init__.py
├── data/
│   ├── tokenized_features.parquet
│   ├── embeddings.parquet
│   └── prediction_cache.parquet
├── registry.db                 # Feast registry
└── online_store.db            # Online store
```

## Commands

```bash
# List all features
feast feature-views list

# Get feature statistics
from feature_repo.features import *
fs = FeatureStore(repo_path="feature_repo")

# Apply feature store configuration
feast apply

# Materialize offline to online store
feast materialize-incremental $(date +%Y-%m-%d)

# View registry
feast registry-dump
```

## Architecture

The feature store is integrated at three levels:

1. **Data Ingestion**: Features extracted from raw text
2. **Training**: Tokenized features stored for reproducibility
3. **Inference**: Features cached for prediction optimization
4. **Monitoring**: Prediction cache enables data drift detection

## Monitoring Integration

Feast integrates with Prometheus via prediction_cache:
- Tracks prediction frequency
- Monitors confidence score distribution
- Detects data drift in label distribution

## Performance Considerations

- **TTL (Time To Live)**: 30 days for features, 7 days for predictions
- **Materialization**: Incremental updates to online store
- **Storage**: Parquet format optimized for analytics

## Future Extensions

1. **Remote Online Store**: Connect to Redis/PostgreSQL for distributed systems
2. **Streaming Source**: Real-time predictions from Kafka
3. **Feature Transformations**: Custom feature engineering pipelines
4. **Data Quality Checks**: Automated validation of feature distributions
"""
