import os
import sys
import torch
import pickle
from src.logger import logging
from src.exception import CustomException
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from dataclasses import dataclass

@dataclass
class BanglaPredictionConfig:
    model_path = os.path.join("artifacts/model_trainer", "bangla_bert_model")
    tokenizer_path = os.path.join("artifacts/data_transformation", "tokenizer.pkl")

class BanglaPredictionPipeline:
    def __init__(self):
        self.config = BanglaPredictionConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        logging.info(f"Prediction device: {self.device}")
    
    def load_model_and_tokenizer(self):
        """Load fine-tuned BanglaERT model and tokenizer"""
        logging.info("Loading fine-tuned BanglaERT model and tokenizer...")
        try:
            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.config.model_path
            )
            self.model.to(self.device)
            self.model.eval()
            
            # Load tokenizer
            with open(self.config.tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
            
            logging.info("Model and tokenizer loaded successfully")
            return self.model, self.tokenizer
        except Exception as e:
            logging.error(f"Error loading model/tokenizer: {str(e)}")
            raise CustomException(e, sys)
    
    def predict(self, text):
        """Predict hate speech label for given Bangla text"""
        logging.info(f"Making prediction for text: {text[:50]}...")
        try:
            if self.model is None or self.tokenizer is None:
                self.load_model_and_tokenizer()
            
            # Tokenize input
            encodings = self.tokenizer(
                text,
                max_length=512,
                truncation=True,
                padding="max_length",
                return_tensors="pt"
            )
            
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                logits = outputs.logits
                prediction = torch.argmax(logits, dim=1).item()
                confidence = torch.softmax(logits, dim=1).max().item()
            
            result = {
                "prediction": prediction,
                "label": "Hate Speech" if prediction == 1 else "Non-Hate",
                "confidence": confidence
            }
            
            logging.info(f"Prediction: {result['label']} (confidence: {confidence:.4f})")
            return result
        
        except Exception as e:
            logging.error(f"Error during prediction: {str(e)}")
            raise CustomException(e, sys)

class BanglaCustomClass:
    """Custom class to handle Bangla text input for hate speech detection"""
    def __init__(self, text: str):
        self.text = text
    
    def get_data_as_dict(self):
        """Return input as dictionary"""
        return {
            'text': self.text
        }
    
    def get_data(self):
        """Return raw text"""
        return self.text
