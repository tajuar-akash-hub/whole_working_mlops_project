from datetime import timedelta
from feast import Entity, FeatureView, FeatureService, Field, FileSource, PushSource
from feast.on_demand_feature_view import on_demand_feature_view
from feast.types import Float32, Int64, String
from feast.infra.offline_stores.file_source import FileSource
import pandas as pd

# Entity definitions
text_sample = Entity(
    name="text_id",
    description="Unique identifier for a Bangla text sample",
    tags={"type": "identifier"},
)

prediction = Entity(
    name="prediction_id",
    description="Unique identifier for a prediction",
    tags={"type": "prediction"},
)

# Data sources for feature views
tokenized_features_source = FileSource(
    path="data/tokenized_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

prediction_cache_source = FileSource(
    path="data/prediction_cache.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

embedding_source = FileSource(
    path="data/embeddings.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# Feature View: Tokenized text features for model input
tokenized_features = FeatureView(
    name="tokenized_features",
    entities=[text_sample],
    ttl=timedelta(days=30),
    source=tokenized_features_source,
    tags={"team": "ml", "version": "1"},
    online=True,
    description="Tokenized Bangla text features (input_ids, attention_mask) for model input",
    owner="ml-team",
)

# Feature View: Model embeddings/hidden states
embedding_features = FeatureView(
    name="embedding_features",
    entities=[text_sample],
    ttl=timedelta(days=30),
    source=embedding_source,
    tags={"team": "ml", "version": "1"},
    online=True,
    description="BanglaERT embeddings and hidden states for predictions",
    owner="ml-team",
)

# Feature View: Prediction cache for inference
prediction_cache = FeatureView(
    name="prediction_cache",
    entities=[prediction],
    ttl=timedelta(days=7),
    source=prediction_cache_source,
    tags={"team": "ml", "version": "1"},
    online=True,
    description="Cached predictions with timestamps and confidence scores",
    owner="ml-team",
)

# Push Source for real-time updates
prediction_push_source = PushSource(
    name="prediction_push",
    batch_source=prediction_cache_source,
)

# Feature Service: Combine features needed for training
training_features = FeatureService(
    name="training_features",
    features=[tokenized_features, embedding_features],
    tags={"stage": "training"},
)

# Feature Service: Combine features needed for inference
inference_features = FeatureService(
    name="inference_features",
    features=[tokenized_features, embedding_features],
    tags={"stage": "inference"},
)

# Feature Service: Prediction monitoring
prediction_monitoring = FeatureService(
    name="prediction_monitoring",
    features=[prediction_cache],
    tags={"stage": "monitoring"},
)

# On-demand feature view: Dynamic feature engineering
# @on_demand_feature_view(
#     sources=[tokenized_features],
#     schema=[
#         Field(name="input_length", dtype=Int64),
#         Field(name="has_bangla", dtype=String),
#     ],
# )
# def feature_engineering(features):
#     """
#     Dynamic feature engineering for additional insights
#     """
#     features["input_length"] = features["input_ids"].apply(lambda x: len(x) if x is not None else 0)
#     features["has_bangla"] = "yes"  # Assume all inputs are Bangla
#     return features
