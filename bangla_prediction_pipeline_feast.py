"""
Bangla Prediction Pipeline with Feast Integration
Loads trained model and makes predictions with feature caching
"""

import os
import torch
import pickle
import logging
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.feature_store_integration import initialize_feature_store
from src.logger import logging as custom_logging

logger = logging.getLogger(__name__)

class BanglaPredictionPipelineFeast:
    """Prediction pipeline with Feast feature store integration"""
    
    def __init__(self, model_dir: str, artifact_dir: str = "artifacts"):
        self.model_dir = Path(model_dir)
        self.artifact_dir = Path(artifact_dir)
        
        # Initialize feature store
        self.feature_store = initialize_feature_store()
        
        # Load model and tokenizer
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cpu')
        
        self.load_model_and_tokenizer()
        logger.info("BanglaPredictionPipelineFeast initialized with Feast feature store")
    
    def load_model_and_tokenizer(self):
        """Load model and tokenizer from saved directory"""
        try:
            tokenizer_path = self.model_dir / "tokenizer"
            model_path = self.model_dir
            
            if not (model_path / "pytorch_model.bin").exists():
                raise FileNotFoundError(f"Model not found at {model_path}")
            
            logger.info(f"Loading tokenizer from {tokenizer_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
            
            logger.info(f"Loading model from {model_path}")
            self.model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("Model and tokenizer loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model or tokenizer: {str(e)}")
            raise
    
    def predict(self, text: str, threshold: float = 0.5) -> dict:
        """
        Make prediction for Bangla text with Feast feature caching
        
        Args:
            text: Input Bangla text
            threshold: Confidence threshold for classification
            
        Returns:
            dict: Prediction results with label and confidence
        """
        try:
            if not self.tokenizer or not self.model:
                raise RuntimeError("Model or tokenizer not loaded")
            
            # Tokenize input
            encodings = self.tokenizer(
                text,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            # Store tokenized features in Feast
            text_id = f"pred_{hash(text) % 10000000}"
            self.feature_store.store_tokenized_features(
                text_ids=[text_id],
                input_ids_list=[encodings['input_ids'].tolist()],
                attention_masks=[encodings['attention_mask'].tolist()],
                texts=[text]
            )
            
            # Make prediction
            with torch.no_grad():
                input_ids = encodings['input_ids'].to(self.device)
                attention_mask = encodings['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.squeeze()
                
                probability = torch.sigmoid(logits).item()
                prediction = 1 if probability > threshold else 0
                
                # Map prediction to label
                label_mapping = {0: "non_hate_speech", 1: "hate_speech"}
                predicted_label = label_mapping[prediction]
            
            # Cache prediction in feature store
            prediction_id = f"pred_{hash(text) % 10000000}"
            self.feature_store.cache_predictions(
                prediction_ids=[prediction_id],
                texts=[text],
                predictions=[prediction],
                confidence_scores=[probability],
                labels=[predicted_label]
            )
            
            logger.info(f"Prediction for text '{text[:50]}...': {predicted_label} (confidence: {probability:.4f})")
            
            return {
                'text': text,
                'prediction': prediction,
                'label': predicted_label,
                'confidence': probability,
                'threshold': threshold
            }
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            raise
    
    def batch_predict(self, texts: list, threshold: float = 0.5) -> list:
        """
        Make predictions for multiple texts
        
        Args:
            texts: List of input texts
            threshold: Confidence threshold
            
        Returns:
            list: List of prediction results
        """
        predictions = []
        for text in texts:
            try:
                pred = self.predict(text, threshold)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Error predicting for text '{text[:50]}...': {str(e)}")
                predictions.append({
                    'text': text,
                    'prediction': None,
                    'label': 'error',
                    'confidence': None,
                    'error': str(e)
                })
        
        return predictions
    
    def get_feature_store_stats(self) -> dict:
        """Get feature store statistics"""
        return self.feature_store.get_feature_statistics()


def predict_bangla_text(text: str, 
                       model_dir: str = "artifacts/model_trainer/bangla_bert_model",
                       threshold: float = 0.5) -> dict:
    """
    Standalone function for making predictions
    
    Args:
        text: Input Bangla text
        model_dir: Path to trained model directory
        threshold: Confidence threshold
        
    Returns:
        dict: Prediction results
    """
    pipeline = BanglaPredictionPipelineFeast(model_dir=model_dir)
    return pipeline.predict(text, threshold=threshold)
