import pandas as pd
import os
from datetime import datetime

os.makedirs("feature_repo/data", exist_ok=True)

# Common columns
base_df = pd.DataFrame({
    "text_id": ["1"],
    "event_timestamp": [datetime.now()],
    "created_timestamp": [datetime.now()]
})

# Tokenized features
df_tok = base_df.copy()
df_tok["input_ids"] = [[1, 2, 3]]
df_tok["attention_mask"] = [[1, 1, 1]]
df_tok.to_parquet("feature_repo/data/tokenized_features.parquet")

# Embeddings
df_emb = base_df.copy()
df_emb["embedding"] = [[0.1, 0.2, 0.3]]
df_emb.to_parquet("feature_repo/data/embeddings.parquet")

# Prediction cache
df_pred = pd.DataFrame({
    "prediction_id": ["1"],
    "event_timestamp": [datetime.now()],
    "created_timestamp": [datetime.now()],
    "prediction": [1],
    "confidence_score": [0.95],
    "text_id": ["1"] # Link to text
})
df_pred.to_parquet("feature_repo/data/prediction_cache.parquet")

print("Dummy data created.")
