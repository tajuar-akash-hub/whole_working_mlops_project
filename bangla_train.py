"""
Training script for Bangla Hate Speech Detection using BanglaERT
Run this script to fine-tune BanglaERT on your hate speech dataset
"""

import os
import sys
import pickle
import json
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustomException
from src.components.bangla_data_transformation import BanglaDataTransformation
from src.components.bangla_model_trainer import BanglaModelTrainer
import requests

def main():
    """Main training pipeline"""
    
    print("="*60)
    print("BANGLA HATE SPEECH DETECTION - TRAINING PIPELINE")
    print("="*60)
    
    try:
        # Step 1: Data Ingestion
        print("\n[STEP 1] Data Ingestion...")
        logging.info("Loading dataset from data-source/main_dataset.csv")
        data = pd.read_csv(os.path.join("data-source", "main_dataset.csv"))
        logging.info(f"Dataset loaded: {data.shape[0]} samples")
        
        # Optional: Quick training mode for demonstration
        # if os.environ.get("QUICK_TRAIN") == "true":
        #    print("⚡ Quick training mode enabled - sampling 100 records")
        #    data = data.sample(min(100, len(data)), random_state=42)
        #    logging.info(f"Subsampled dataset for quick training: {data.shape[0]} samples")

        # Create artifact directories
        os.makedirs(os.path.join("artifacts/data_ingestion"), exist_ok=True)
        
        # Save raw data
        raw_data_path = os.path.join("artifacts/data_ingestion", "raw.csv")
        data.to_csv(raw_data_path, index=False)
        logging.info(f"Raw data saved to {raw_data_path}")
        
        # Split data
        train_data, test_data = train_test_split(data, test_size=0.20, random_state=42)
        train_data_path = os.path.join("artifacts/data_ingestion", "train.csv")
        test_data_path = os.path.join("artifacts/data_ingestion", "test.csv")
        
        train_data.to_csv(train_data_path, index=False, header=True)
        test_data.to_csv(test_data_path, index=False, header=True)
        
        print(f"✓ Data ingested successfully")
        print(f"  Train: {train_data_path}")
        print(f"  Test:  {test_data_path}")
        
        # Step 2: Data Transformation (Tokenization)
        print("\n[STEP 2] Data Transformation (Tokenization)...")
        data_transformation = BanglaDataTransformation()
        train_data_dict, test_data_dict, tokenizer = data_transformation.initiate_data_transformation(
            train_data_path, test_data_path
        )
        print(f"✓ Data transformation completed")
        print(f"  Train samples: {len(train_data_dict['labels'])}")
        print(f"  Test samples:  {len(test_data_dict['labels'])}")
        
        # Step 3: Model Training
        print("\n[STEP 3] Fine-tuning BanglaERT Model...")
        print("⚠️  This may take a while on CPU (typically 30 mins - 2 hours)")
        model_trainer = BanglaModelTrainer()
        metrics = model_trainer.initiate_model_trainer(train_data_dict, test_data_dict)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\nFinal Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"\nModel saved at: artifacts/model_trainer/bangla_bert_model")
        
        # Save training results to pickle and JSON
        print("\n[STEP 4] Saving Training Results...")
        artifacts_dir = "artifacts/model_trainer"
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Create training summary
        training_summary = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'train_samples': len(train_data_dict['labels']),
            'test_samples': len(test_data_dict['labels']),
            'model_name': 'BanglaERT (csebuetnlp/banglabert)',
            'status': 'completed',
        }
        
        # Save as pickle
        pickle_path = os.path.join(artifacts_dir, 'training_results.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(training_summary, f)
        print(f"✓ Pickle file saved: {pickle_path}")
        
        # Save as JSON (human-readable)
        json_path = os.path.join(artifacts_dir, 'training_results.json')
        with open(json_path, 'w') as f:
            json.dump(training_summary, f, indent=2)
        print(f"✓ JSON file saved: {json_path}")
        
        # Save train/test data info as pickle
        data_info = {
            'train_samples': len(train_data_dict['labels']),
            'test_samples': len(test_data_dict['labels']),
            'total_samples': len(train_data_dict['labels']) + len(test_data_dict['labels']),
            'feature_dim': len(train_data_dict['input_ids'][0]) if train_data_dict['input_ids'] else 0,
            'train_label_distribution': {
                '0': int((train_data_dict['labels'] == 0).sum()),
                '1': int((train_data_dict['labels'] == 1).sum()),
            },
            'test_label_distribution': {
                '0': int((test_data_dict['labels'] == 0).sum()),
                '1': int((test_data_dict['labels'] == 1).sum()),
            }
        }
        
        data_info_path = os.path.join(artifacts_dir, 'data_info.pkl')
        with open(data_info_path, 'wb') as f:
            pickle.dump(data_info, f)
        print(f"✓ Data info pickle saved: {data_info_path}")
        
        # Save complete training config
        config = {
            'batch_size': 4,
            'num_epochs': 1,
            'learning_rate': 2e-5,
            'model': 'csebuetnlp/banglabert',
            'max_length': 512,
            'test_size': 0.20,
            'random_state': 42,
        }
        
        config_path = os.path.join(artifacts_dir, 'training_config.pkl')
        with open(config_path, 'wb') as f:
            pickle.dump(config, f)
        print(f"✓ Training config pickle saved: {config_path}")
        
        print("="*60)

        # Sample prediction request (uncomment to test)
        """
        print("\n[STEP 5] Sample Prediction Request...")
        response = requests.post('http://localhost:5000/predict', 
          json={'text': 'আপনার বাংলা পাঠ্য'})
        print("✓ Prediction response:", response.json())
        """
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
