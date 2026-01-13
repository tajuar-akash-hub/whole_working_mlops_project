import os
import sys
import torch
import numpy as np
import pandas as pd
import mlflow
import mlflow.pytorch
from datetime import datetime
from src.logger import logging
from src.exception import CustomException
from dataclasses import dataclass
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

@dataclass
class BanglaModelTrainingConfig:
    model_save_path = os.path.join("artifacts/model_trainer", "bangla_bert_model")
    mlflow_uri = "file:./mlruns"  # Local file-based backend instead of server
    experiment_name = "Bangla_HateSpeech_Detection"

class BanglaDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for Bangla hate speech data"""
    def __init__(self, encodings, labels):
        self.input_ids = encodings['input_ids']
        self.attention_mask = encodings['attention_mask']
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.input_ids[idx], dtype=torch.long),
            'attention_mask': torch.tensor(self.attention_mask[idx], dtype=torch.long),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

class BanglaModelTrainer:
    def __init__(self):
        self.config = BanglaModelTrainingConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Using device: {self.device}")
        
        # Configure MLFlow
        mlflow.set_tracking_uri(self.config.mlflow_uri)
        mlflow.set_experiment(self.config.experiment_name)
        
        self.run_name = f"training_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.model = None
        self.optimizer = None
    
    def load_model(self):
        """Load pre-trained BanglaERT model for binary classification"""
        logging.info("Loading BanglaERT model...")
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                "csebuetnlp/banglabert",
                num_labels=2
            )
            self.model.to(self.device)
            logging.info("BanglaERT model loaded successfully")
            return self.model
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise CustomException(e, sys)
    
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        import gc
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for i, batch in enumerate(progress_bar):
            self.optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
            
            # Aggressive memory cleanup every 10 steps
            if i % 10 == 0:
                del input_ids, attention_mask, labels, outputs, loss
                gc.collect()
        
        avg_loss = total_loss / len(train_loader)
        logging.info(f"Epoch {epoch} - Average Loss: {avg_loss:.4f}")
        return avg_loss
    
    def evaluate(self, eval_loader):
        """Evaluate model on validation/test set"""
        self.model.eval()
        predictions = []
        true_labels = []
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                
                logits = outputs.logits
                batch_predictions = torch.argmax(logits, dim=1).cpu().numpy()
                predictions.extend(batch_predictions)
                true_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(true_labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(true_labels, predictions, average='weighted', zero_division=0)
        avg_loss = total_loss / len(eval_loader)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'loss': avg_loss
        }
        
        return metrics, predictions, true_labels
    
    def initiate_model_trainer(self, train_data, test_data):
        """Fine-tune BanglaERT on hate speech dataset"""
        logging.info("BanglaERT fine-tuning has been started")
        try:
            # Hyperparameters (optimized for full training on CPU)
            batch_size = 1
            num_epochs = 1
            learning_rate = 2e-5
            
            logging.info(f"Hyperparameters: batch_size={batch_size}, epochs={num_epochs}, lr={learning_rate}")
            
            # Load model
            self.load_model()
            
            # Create datasets
            train_dataset = BanglaDataset(
                {'input_ids': train_data['input_ids'], 'attention_mask': train_data['attention_mask']},
                train_data['labels']
            )
            
            test_dataset = BanglaDataset(
                {'input_ids': test_data['input_ids'], 'attention_mask': test_data['attention_mask']},
                test_data['labels']
            )
            
            # Create dataloaders
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=batch_size)
            
            logging.info(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")
            
            # Setup optimizer
            self.optimizer = AdamW(self.model.parameters(), lr=learning_rate)
            logging.info("Optimizer setup completed")
            
            # Training loop with MLflow
            with mlflow.start_run(run_name=f"BanglaERT_{self.run_name}") as run:
                mlflow.log_params({
                    'batch_size': batch_size,
                    'num_epochs': num_epochs,
                    'learning_rate': learning_rate,
                    'device': str(self.device)
                })
                
                best_f1 = 0
                
                for epoch in range(1, num_epochs + 1):
                    # Training
                    train_loss = self.train_epoch(train_loader, epoch)
                    mlflow.log_metric("train_loss", train_loss, step=epoch)
                    
                    # Evaluation
                    test_metrics, _, _ = self.evaluate(test_loader)
                    
                    logging.info(f"\nEpoch {epoch} Test Results:")
                    logging.info(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
                    logging.info(f"  Precision: {test_metrics['precision']:.4f}")
                    logging.info(f"  Recall:    {test_metrics['recall']:.4f}")
                    logging.info(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
                    
                    # Log metrics to MLflow
                    for metric_name, metric_value in test_metrics.items():
                        mlflow.log_metric(f"test_{metric_name}", metric_value, step=epoch)
                    
                    # Save best model
                    if test_metrics['f1_score'] > best_f1:
                        best_f1 = test_metrics['f1_score']
                        os.makedirs(self.config.model_save_path, exist_ok=True)
                        self.model.save_pretrained(self.config.model_save_path)
                        logging.info(f"Best model saved at epoch {epoch} with F1: {best_f1:.4f}")
                
                # Final results from last epoch
                final_metrics = test_metrics
                mlflow.log_metric("final_f1_score", final_metrics['f1_score'])
                
                logging.info("\n" + "="*50)
                logging.info("FINAL TEST RESULTS (from last epoch)")
                logging.info("="*50)
                for metric_name, metric_value in final_metrics.items():
                    logging.info(f"{metric_name.upper()}: {metric_value:.4f}")
                logging.info("="*50)
                
                # Free memory before model logging
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Log model to MLflow
                mlflow.pytorch.log_model(self.model, "bangla_bert_hate_speech_model")
                
            return final_metrics
            
        except Exception as e:
            logging.error("Error occurred in model training stage")
            raise CustomException(e, sys)
