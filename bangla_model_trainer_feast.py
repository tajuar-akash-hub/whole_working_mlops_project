"""
Bangla Model Trainer with Feast Integration
Fine-tunes BanglaERT for hate speech detection with feature store support
"""

import os
import torch
import pickle
import logging
import numpy as np
from pathlib import Path
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
import mlflow.pytorch

from src.logger import logging as custom_logging
from src.feature_store_integration import initialize_feature_store

logger = logging.getLogger(__name__)

class BanglaDataset(Dataset):
    """PyTorch Dataset for tokenized Bangla text data"""
    
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item
    
    def __len__(self):
        return len(self.labels)


class BanglaModelTrainer:
    """Trainer for BanglaERT model with Feast feature store integration"""
    
    def __init__(self, artifacts_dir: str):
        self.artifacts_dir = Path(artifacts_dir)
        self.model_trainer_dir = self.artifacts_dir / "model_trainer"
        self.model_trainer_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize feature store
        self.feature_store = initialize_feature_store()
        
        # MLflow setup
        mlflow.set_tracking_uri("file:./mlruns")
        
        logger.info("BanglaModelTrainer initialized with Feast feature store")
    
    def load_tokenizer(self):
        """Load or download BanglaERT tokenizer"""
        try:
            tokenizer_path = self.model_trainer_dir / "tokenizer"
            if tokenizer_path.exists():
                logger.info(f"Loading tokenizer from {tokenizer_path}")
                return AutoTokenizer.from_pretrained(str(tokenizer_path))
            else:
                logger.info("Downloading BanglaERT tokenizer...")
                tokenizer = AutoTokenizer.from_pretrained("csebuetnlp/banglabert")
                tokenizer.save_pretrained(str(tokenizer_path))
                logger.info(f"Tokenizer saved to {tokenizer_path}")
                return tokenizer
        except Exception as e:
            logger.error(f"Error loading tokenizer: {str(e)}")
            raise
    
    def load_model(self):
        """Load or initialize BanglaERT model"""
        try:
            model_path = self.model_trainer_dir / "bangla_bert_model"
            if model_path.exists() and (model_path / "pytorch_model.bin").exists():
                logger.info(f"Loading model from {model_path}")
                return AutoModelForSequenceClassification.from_pretrained(str(model_path))
            else:
                logger.info("Downloading BanglaERT model for fine-tuning...")
                model = AutoModelForSequenceClassification.from_pretrained(
                    "csebuetnlp/banglabert",
                    num_labels=1  # Binary classification with BCEWithLogitsLoss
                )
                logger.info("Model downloaded successfully")
                return model
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def save_model(self, model, tokenizer):
        """Save trained model and tokenizer"""
        try:
            model_path = self.model_trainer_dir / "bangla_bert_model"
            model.save_pretrained(str(model_path))
            tokenizer.save_pretrained(str(model_path))
            logger.info(f"Model and tokenizer saved to {model_path}")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    def train_epoch(self, model, train_loader, optimizer, device):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device).unsqueeze(1)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            loss_fn = BCEWithLogitsLoss()
            loss = loss_fn(logits, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def evaluate(self, model, test_loader, device):
        """Evaluate model on test set"""
        model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.squeeze()
                
                predictions = (torch.sigmoid(logits) > 0.5).int()
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    def initiate_model_trainer(self, train_data, test_data, train_labels, test_labels):
        """Main training function with Feast integration"""
        try:
            mlflow.start_run()
            
            # Set MLflow parameters
            batch_size = 4  # CPU-optimized
            num_epochs = 1  # Single epoch for CPU
            learning_rate = 2e-5
            
            mlflow.log_params({
                'batch_size': batch_size,
                'num_epochs': num_epochs,
                'learning_rate': learning_rate,
                'model': 'BanglaERT',
            })
            
            device = torch.device('cpu')
            logger.info(f"Using device: {device}")
            
            # Load tokenizer and model
            tokenizer = self.load_tokenizer()
            model = self.load_model()
            model.to(device)
            
            # Tokenize data
            logger.info("Tokenizing training data...")
            train_encodings = tokenizer(
                list(train_data),
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            logger.info("Tokenizing test data...")
            test_encodings = tokenizer(
                list(test_data),
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            # Store tokenized features in Feast
            train_text_ids = [f"train_{i}" for i in range(len(train_data))]
            test_text_ids = [f"test_{i}" for i in range(len(test_data))]
            
            logger.info("Storing tokenized features in Feast feature store...")
            self.feature_store.store_tokenized_features(
                text_ids=train_text_ids,
                input_ids_list=train_encodings['input_ids'].tolist(),
                attention_masks=train_encodings['attention_mask'].tolist(),
                texts=list(train_data)
            )
            
            self.feature_store.store_tokenized_features(
                text_ids=test_text_ids,
                input_ids_list=test_encodings['input_ids'].tolist(),
                attention_masks=test_encodings['attention_mask'].tolist(),
                texts=list(test_data)
            )
            
            # Create datasets and dataloaders
            train_dataset = BanglaDataset(train_encodings, train_labels)
            test_dataset = BanglaDataset(test_encodings, test_labels)
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=batch_size)
            
            # Setup optimizer
            optimizer = AdamW(model.parameters(), lr=learning_rate)
            
            # Training loop
            logger.info("Starting model training...")
            for epoch in range(num_epochs):
                logger.info(f"Epoch {epoch + 1}/{num_epochs}")
                
                train_loss = self.train_epoch(model, train_loader, optimizer, device)
                logger.info(f"Train loss: {train_loss:.4f}")
                mlflow.log_metric('train_loss', train_loss, step=epoch)
                
                # Evaluate
                metrics = self.evaluate(model, test_loader, device)
                logger.info(f"Test metrics - Accuracy: {metrics['accuracy']:.4f}, "
                           f"Precision: {metrics['precision']:.4f}, "
                           f"Recall: {metrics['recall']:.4f}, "
                           f"F1: {metrics['f1_score']:.4f}")
                
                mlflow.log_metrics({
                    'test_accuracy': metrics['accuracy'],
                    'test_precision': metrics['precision'],
                    'test_recall': metrics['recall'],
                    'test_f1': metrics['f1_score']
                }, step=epoch)
            
            # Save model and tokenizer
            self.save_model(model, tokenizer)
            
            # Log model to MLflow
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="bangla_bert_model",
                code_paths=[os.path.abspath(__file__)]
            )
            
            # Get and log feature store statistics
            feat_stats = self.feature_store.get_feature_statistics()
            mlflow.log_dict(feat_stats, "feature_store_stats.json")
            logger.info(f"Feature store statistics: {feat_stats}")
            
            logger.info("Model training completed successfully!")
            mlflow.end_run()
            
            return True
            
        except Exception as e:
            logger.error(f"Error in model training: {str(e)}")
            mlflow.end_run()
            raise
