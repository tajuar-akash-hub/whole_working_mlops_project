import os
import sys
import pandas as pd
import numpy as np
from src.logger import logging
from src.exception import CustomException
from dataclasses import dataclass
from transformers import AutoTokenizer
import pickle

@dataclass
class BanglaDataTransformationConfig:
    tokenizer_path = os.path.join("artifacts/data_transformation", "tokenizer.pkl")
    train_tokenized_path = os.path.join("artifacts/data_transformation", "train_tokenized.pkl")
    test_tokenized_path = os.path.join("artifacts/data_transformation", "test_tokenized.pkl")

class BanglaDataTransformation:
    def __init__(self):
        self.config = BanglaDataTransformationConfig()
        self.tokenizer = None
        self.max_length = 64  # Reverted to 64 to prevent OOM
    
    def load_tokenizer(self):
        """Load BanglaERT tokenizer"""
        logging.info("Loading BanglaERT tokenizer...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("csebuetnlp/banglabert")
            logging.info("BanglaERT tokenizer loaded successfully")
            return self.tokenizer
        except Exception as e:
            logging.error(f"Error loading tokenizer: {str(e)}")
            raise CustomException(e, sys)
    
    def tokenize_texts(self, texts):
        """Tokenize Bangla texts"""
        logging.info(f"Tokenizing {len(texts)} texts...")
        try:
            encodings = self.tokenizer(
                texts.tolist(),
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
                return_tensors=None
            )
            logging.info("Tokenization completed")
            return encodings
        except Exception as e:
            logging.error(f"Error during tokenization: {str(e)}")
            raise CustomException(e, sys)
    
    def initiate_data_transformation(self, train_path, test_path):
        """Transform train and test data"""
        logging.info("Data Transformation has been started")
        try:
            # Load data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            
            logging.info(f"Train data shape: {train_df.shape}")
            logging.info(f"Test data shape: {test_df.shape}")
            
            # Load tokenizer
            self.load_tokenizer()
            
            # Extract texts and labels
            X_train = train_df['text']
            y_train = train_df['label'].values
            
            X_test = test_df['text']
            y_test = test_df['label'].values
            
            # Tokenize
            train_encodings = self.tokenize_texts(X_train)
            test_encodings = self.tokenize_texts(X_test)
            
            # Create artifact directory
            os.makedirs(os.path.dirname(self.config.tokenizer_path), exist_ok=True)
            
            # Save tokenizer
            with open(self.config.tokenizer_path, 'wb') as f:
                pickle.dump(self.tokenizer, f)
            logging.info(f"Tokenizer saved to {self.config.tokenizer_path}")
            
            # Save tokenized data
            train_data = {
                'input_ids': train_encodings['input_ids'],
                'attention_mask': train_encodings['attention_mask'],
                'labels': y_train
            }
            
            test_data = {
                'input_ids': test_encodings['input_ids'],
                'attention_mask': test_encodings['attention_mask'],
                'labels': y_test
            }
            
            with open(self.config.train_tokenized_path, 'wb') as f:
                pickle.dump(train_data, f)
            
            with open(self.config.test_tokenized_path, 'wb') as f:
                pickle.dump(test_data, f)
            
            logging.info("Data Transformation has been completed!")
            logging.info(f"Train samples: {len(y_train)}, Test samples: {len(y_test)}")
            
            return train_data, test_data, self.tokenizer
            
        except Exception as e:
            logging.error("Error occurred in data transformation stage")
            raise CustomException(e, sys)
