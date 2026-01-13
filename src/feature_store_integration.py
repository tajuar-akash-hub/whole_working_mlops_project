"""
Feast Feature Store Integration
Handles feature materialization, retrieval, and caching for the Bangla hate speech detection model
"""

import os
import pickle
import logging
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from feast import FeatureStore
from src.logger import logging as custom_logging

logger = logging.getLogger(__name__)

class FeastFeatureStoreIntegration:
    """Integration layer for Feast feature store"""
    
    def __init__(self, feature_repo_path: str = "feature_repo"):
        """
        Initialize Feast feature store
        
        Args:
            feature_repo_path: Path to Feast feature repository
        """
        self.feature_repo_path = feature_repo_path
        
        try:
            self.fs = FeatureStore(repo_path=feature_repo_path)
            logger.info(f"Feast feature store initialized from {feature_repo_path}")
        except Exception as e:
            logger.warning(f"Could not initialize Feast: {str(e)}. Feature store operations will be limited.")
            self.fs = None
    
    def store_tokenized_features(self, 
                                text_ids: list,
                                input_ids_list: list,
                                attention_masks: list,
                                texts: list) -> bool:
        """
        Store tokenized features in the offline feature store
        
        Args:
            text_ids: List of unique text identifiers
            input_ids_list: List of tokenized input IDs
            attention_masks: List of attention masks
            texts: List of original texts
            
        Returns:
            bool: True if successful
        """
        if self.fs is None:
            logger.warning("Feature store not available, skipping tokenized feature storage")
            return False
        
        try:
            # Create DataFrame with features
            features_df = pd.DataFrame({
                'text_id': text_ids,
                'input_ids': input_ids_list,
                'attention_mask': attention_masks,
                'text_preview': [text[:50] for text in texts],
                'event_timestamp': [datetime.utcnow()] * len(text_ids),
                'created_timestamp': [datetime.utcnow()] * len(text_ids),
            })
            
            # Save to parquet for offline store
            data_path = Path(self.feature_repo_path) / "data"
            data_path.mkdir(exist_ok=True)
            
            features_df.to_parquet(str(data_path / "tokenized_features.parquet"))
            logger.info(f"Stored {len(text_ids)} tokenized features")
            return True
            
        except Exception as e:
            logger.error(f"Error storing tokenized features: {str(e)}")
            return False
    
    def store_embeddings(self, 
                        text_ids: list,
                        hidden_states: list) -> bool:
        """
        Store model embeddings for feature caching
        
        Args:
            text_ids: List of unique text identifiers
            hidden_states: List of embedding vectors
            
        Returns:
            bool: True if successful
        """
        if self.fs is None:
            logger.warning("Feature store not available, skipping embedding storage")
            return False
        
        try:
            embeddings_df = pd.DataFrame({
                'text_id': text_ids,
                'embedding': hidden_states,
                'embedding_dim': [len(h) if isinstance(h, (list, np.ndarray)) else 0 for h in hidden_states],
                'event_timestamp': [datetime.utcnow()] * len(text_ids),
                'created_timestamp': [datetime.utcnow()] * len(text_ids),
            })
            
            data_path = Path(self.feature_repo_path) / "data"
            data_path.mkdir(exist_ok=True)
            
            embeddings_df.to_parquet(str(data_path / "embeddings.parquet"))
            logger.info(f"Stored {len(text_ids)} embeddings")
            return True
            
        except Exception as e:
            logger.error(f"Error storing embeddings: {str(e)}")
            return False
    
    def cache_predictions(self,
                         prediction_ids: list,
                         texts: list,
                         predictions: list,
                         confidence_scores: list,
                         labels: list) -> bool:
        """
        Cache predictions for monitoring and reuse
        
        Args:
            prediction_ids: Unique prediction identifiers
            texts: Original input texts
            predictions: Model predictions (0 or 1)
            confidence_scores: Confidence scores (0-1)
            labels: Predicted labels ('hate_speech' or 'non_hate_speech')
            
        Returns:
            bool: True if successful
        """
        if self.fs is None:
            logger.warning("Feature store not available, skipping prediction caching")
            return False
        
        try:
            predictions_df = pd.DataFrame({
                'prediction_id': prediction_ids,
                'text_preview': [text[:50] for text in texts],
                'prediction': predictions,
                'confidence_score': confidence_scores,
                'predicted_label': labels,
                'event_timestamp': [datetime.utcnow()] * len(prediction_ids),
                'created_timestamp': [datetime.utcnow()] * len(prediction_ids),
            })
            
            data_path = Path(self.feature_repo_path) / "data"
            data_path.mkdir(exist_ok=True)
            
            # Append to existing cache
            cache_file = data_path / "prediction_cache.parquet"
            if cache_file.exists():
                existing_df = pd.read_parquet(str(cache_file))
                predictions_df = pd.concat([existing_df, predictions_df], ignore_index=True)
            
            predictions_df.to_parquet(str(cache_file))
            logger.info(f"Cached {len(prediction_ids)} predictions")
            return True
            
        except Exception as e:
            logger.error(f"Error caching predictions: {str(e)}")
            return False
    
    def get_cached_prediction(self, text_hash: str) -> dict:
        """
        Retrieve cached prediction for duplicate text
        
        Args:
            text_hash: Hash of input text
            
        Returns:
            dict: Cached prediction or None if not found
        """
        if self.fs is None:
            return None
        
        try:
            cache_file = Path(self.feature_repo_path) / "data" / "prediction_cache.parquet"
            if not cache_file.exists():
                return None
            
            cache_df = pd.read_parquet(str(cache_file))
            # In production, would match by text_hash; here we use text preview
            return None  # Simplified; real implementation would use hashing
            
        except Exception as e:
            logger.warning(f"Error retrieving cached prediction: {str(e)}")
            return None
    
    def materialize_features(self, start_date: str = None, end_date: str = None) -> bool:
        """
        Materialize features from offline to online store
        
        Args:
            start_date: Start date for materialization
            end_date: End date for materialization
            
        Returns:
            bool: True if successful
        """
        if self.fs is None:
            logger.warning("Feature store not available, skipping materialization")
            return False
        
        try:
            if start_date and end_date:
                self.fs.materialize(start_date, end_date)
            else:
                self.fs.materialize_incremental(pd.Timestamp.utcnow())
            
            logger.info("Features materialized to online store")
            return True
            
        except Exception as e:
            logger.warning(f"Error materializing features: {str(e)}")
            return False
    
    def get_feature_statistics(self) -> dict:
        """
        Get feature store statistics
        
        Returns:
            dict: Statistics about stored features
        """
        stats = {
            'tokenized_features': 0,
            'embeddings': 0,
            'cached_predictions': 0,
            'feature_repo_size_mb': 0,
        }
        
        try:
            data_path = Path(self.feature_repo_path) / "data"
            if data_path.exists():
                # Count records in parquet files
                for parquet_file in data_path.glob("*.parquet"):
                    df = pd.read_parquet(str(parquet_file))
                    if 'tokenized_features' in parquet_file.name:
                        stats['tokenized_features'] = len(df)
                    elif 'embeddings' in parquet_file.name:
                        stats['embeddings'] = len(df)
                    elif 'prediction_cache' in parquet_file.name:
                        stats['cached_predictions'] = len(df)
                
                # Calculate total size
                total_size = sum(f.stat().st_size for f in data_path.glob("*.parquet"))
                stats['feature_repo_size_mb'] = round(total_size / (1024 * 1024), 2)
            
            logger.info(f"Feature store statistics: {stats}")
            return stats
            
        except Exception as e:
            logger.warning(f"Error retrieving feature statistics: {str(e)}")
            return stats


def initialize_feature_store(feature_repo_path: str = "feature_repo") -> FeastFeatureStoreIntegration:
    """
    Initialize and return Feast feature store integration
    
    Args:
        feature_repo_path: Path to Feast feature repository
        
    Returns:
        FeastFeatureStoreIntegration: Initialized feature store
    """
    return FeastFeatureStoreIntegration(feature_repo_path)
