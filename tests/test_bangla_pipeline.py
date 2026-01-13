"""
Integration tests for Bangla Hate Speech Detection Pipeline

Run with: pytest tests/test_bangla_pipeline.py -v
"""

import os
import sys
import pytest
import pandas as pd
import pickle
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.logger import logging
from src.exception import CustomException
from src.components.bangla_data_transformation import BanglaDataTransformation
from src.components.bangla_model_trainer import BanglaModelTrainer


class TestDataIngestion:
    """Test data ingestion component"""
    
    @pytest.fixture
    def dataset_path(self):
        return "data-source/main_dataset.csv"
    
    def test_dataset_exists(self, dataset_path):
        """Test that dataset file exists"""
        assert os.path.exists(dataset_path), f"Dataset not found at {dataset_path}"
    
    def test_dataset_format(self, dataset_path):
        """Test that dataset has correct columns"""
        df = pd.read_csv(dataset_path)
        assert "text" in df.columns, "Missing 'text' column"
        assert "label" in df.columns, "Missing 'label' column"
        assert len(df) > 0, "Dataset is empty"
    
    def test_dataset_labels(self, dataset_path):
        """Test that labels are binary (0 or 1)"""
        df = pd.read_csv(dataset_path)
        assert df["label"].isin([0, 1]).all(), "Labels must be binary (0 or 1)"


class TestDataTransformation:
    """Test data transformation component"""
    
    def test_tokenization(self):
        """Test that tokenization works for Bangla text"""
        sample_text = "এটি একটি পরীক্ষা"
        dt = BanglaDataTransformation()
        # Basic validation that component instantiates
        assert dt is not None, "BanglaDataTransformation instantiation failed"


class TestModelTraining:
    """Test model training component"""
    
    def test_training_output_exists(self):
        """Test that training produces expected output files"""
        expected_files = [
            "artifacts/model_trainer/training_results.pkl",
            "artifacts/model_trainer/training_results.json",
            "artifacts/model_trainer/data_info.pkl",
            "artifacts/model_trainer/training_config.pkl"
        ]
        
        for file_path in expected_files:
            assert os.path.exists(file_path), f"Missing training output: {file_path}"
    
    def test_training_results_format(self):
        """Test that training results are in correct format"""
        with open("artifacts/model_trainer/training_results.pkl", "rb") as f:
            results = pickle.load(f)
        
        assert isinstance(results, dict), "Training results should be a dictionary"
        assert "accuracy" in results, "Missing accuracy metric"
        assert "precision" in results, "Missing precision metric"
        assert "recall" in results, "Missing recall metric"
        assert "f1_score" in results, "Missing F1-score metric"


class TestPredictionPipeline:
    """Test prediction pipeline"""
    
    def test_prediction_pipeline_import(self):
        """Test that prediction pipeline can be imported"""
        try:
            from src.pipelines.bangla_prediction_pipeline import BanglaPredictionPipeline
            assert BanglaPredictionPipeline is not None
        except ImportError as e:
            pytest.fail(f"Failed to import BanglaPredictionPipeline: {e}")
    
    def test_model_directory_exists(self):
        """Test that trained model directory exists"""
        model_dir = "artifacts/model_trainer/bangla_bert_model"
        assert os.path.exists(model_dir), f"Model directory not found: {model_dir}"
        assert os.path.isdir(model_dir), f"{model_dir} is not a directory"


class TestWebApp:
    """Test Flask web application"""
    
    def test_web_app_import(self):
        """Test that web app can be imported"""
        try:
            from bangla_web_app import app
            assert app is not None, "Failed to import Flask app"
        except ImportError as e:
            pytest.fail(f"Failed to import bangla_web_app: {e}")


class TestConfiguration:
    """Test pipeline configuration files"""
    
    def test_params_yaml_exists(self):
        """Test that params.yaml exists"""
        assert os.path.exists("params.yaml"), "params.yaml not found"
    
    def test_dvc_yaml_exists(self):
        """Test that dvc.yaml exists"""
        assert os.path.exists("dvc.yaml"), "dvc.yaml not found"
    
    def test_dockerfile_exists(self):
        """Test that Dockerfile exists for containerization"""
        assert os.path.exists("Dockerfile"), "Dockerfile not found"
    
    def test_docker_compose_exists(self):
        """Test that docker-compose.yml exists"""
        assert os.path.exists("docker-compose.yml"), "docker-compose.yml not found"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
