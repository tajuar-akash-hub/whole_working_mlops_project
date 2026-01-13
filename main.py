"""
Main entry point for Bangla Hate Speech Detection MLOps pipeline

This script orchestrates the entire pipeline:
1. Data Ingestion - loads Bangla hate speech dataset
2. Data Transformation - tokenization and preprocessing for BERT
3. Model Training - fine-tune BanglaERT on hate speech detection

For training: python bangla_train.py
For web interface: python bangla_web_app.py
For prediction: Use BanglaPredictionPipeline from src.pipelines.bangla_prediction_pipeline
"""

from src.logger import logging
from src.exception import CustomException
from bangla_train import main as train_main

if __name__ == "__main__":
    try:
        logging.info("Starting Bangla Hate Speech Detection Pipeline...")
        train_main()
        logging.info("Pipeline completed successfully!")
    except Exception as e:
        raise CustomException(e, sys)
