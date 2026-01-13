import os
import pandas as pd
import numpy as np
from src.logger import logging
from src.exception import CustomException
from dataclasses import dataclass
from typing import Tuple, Dict

@dataclass
class DataValidationConfig:
    validation_report_path = os.path.join("artifacts/data_validation", "validation_report.txt")

class DataValidation:
    """
    Validates data quality and schema before processing
    """
    def __init__(self):
        self.config = DataValidationConfig()
        self.issues = []
    
    def validate_schema(self, df: pd.DataFrame, required_columns: list) -> bool:
        """Check if dataframe has required columns"""
        logging.info("Validating data schema...")
        missing_cols = set(required_columns) - set(df.columns)
        
        if missing_cols:
            msg = f"Missing required columns: {missing_cols}"
            logging.error(msg)
            self.issues.append(msg)
            return False
        
        logging.info("✓ Schema validation passed")
        return True
    
    def validate_data_types(self, df: pd.DataFrame) -> bool:
        """Check data types"""
        logging.info("Validating data types...")
        
        # Text column should be string
        if df['text'].dtype != 'object':
            msg = f"'text' column should be string, got {df['text'].dtype}"
            logging.error(msg)
            self.issues.append(msg)
            return False
        
        # Label should be numeric
        if df['label'].dtype not in ['int64', 'int32', 'float64']:
            msg = f"'label' column should be numeric, got {df['label'].dtype}"
            logging.error(msg)
            self.issues.append(msg)
            return False
        
        logging.info("✓ Data type validation passed")
        return True
    
    def validate_labels(self, df: pd.DataFrame, expected_classes: list = [0, 1]) -> bool:
        """Check if labels are valid"""
        logging.info("Validating labels...")
        
        unique_labels = df['label'].unique()
        invalid_labels = set(unique_labels) - set(expected_classes)
        
        if invalid_labels:
            msg = f"Found invalid labels: {invalid_labels}. Expected: {expected_classes}"
            logging.error(msg)
            self.issues.append(msg)
            return False
        
        label_dist = df['label'].value_counts()
        logging.info(f"Label distribution:\n{label_dist}")
        
        # Check for class imbalance
        if len(label_dist) > 1:
            ratio = label_dist.max() / label_dist.min()
            if ratio > 5:
                msg = f"High class imbalance detected (ratio: {ratio:.2f})"
                logging.warning(msg)
                self.issues.append(f"⚠️  {msg}")
        
        logging.info("✓ Label validation passed")
        return True
    
    def validate_text_content(self, df: pd.DataFrame) -> bool:
        """Check text quality"""
        logging.info("Validating text content...")
        
        # Check for empty texts
        empty_texts = df[df['text'].str.strip() == ''].shape[0]
        if empty_texts > 0:
            msg = f"Found {empty_texts} empty text samples"
            logging.warning(msg)
            self.issues.append(f"⚠️  {msg}")
        
        # Check for duplicates
        duplicates = df['text'].duplicated().sum()
        if duplicates > 0:
            msg = f"Found {duplicates} duplicate texts"
            logging.warning(msg)
            self.issues.append(f"⚠️  {msg}")
        
        # Check text length
        text_lengths = df['text'].str.len()
        logging.info(f"Text length stats:\n  Min: {text_lengths.min()}\n  Max: {text_lengths.max()}\n  Mean: {text_lengths.mean():.0f}")
        
        logging.info("✓ Text content validation passed")
        return True
    
    def generate_report(self) -> str:
        """Generate validation report"""
        report = "="*60 + "\n"
        report += "DATA VALIDATION REPORT\n"
        report += "="*60 + "\n"
        
        if not self.issues:
            report += "✓ All validations passed!\n"
        else:
            report += "Issues found:\n"
            for issue in self.issues:
                report += f"  {issue}\n"
        
        report += "="*60
        return report
    
    def validate_data(self, csv_path: str) -> Dict:
        """Run all validations"""
        logging.info(f"Starting data validation for {csv_path}")
        
        try:
            df = pd.read_csv(csv_path)
            logging.info(f"Loaded {len(df)} samples")
            
            # Run all validations
            schema_valid = self.validate_schema(df, ['text', 'label'])
            types_valid = self.validate_data_types(df) if schema_valid else False
            labels_valid = self.validate_labels(df) if types_valid else False
            text_valid = self.validate_text_content(df) if labels_valid else False
            
            # Generate report
            report = self.generate_report()
            
            # Save report
            os.makedirs(os.path.dirname(self.config.validation_report_path), exist_ok=True)
            with open(self.config.validation_report_path, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logging.info(f"Validation report saved to {self.config.validation_report_path}")
            
            return {
                'valid': schema_valid and types_valid and labels_valid and text_valid,
                'report': report,
                'samples': len(df),
                'issues': self.issues
            }
            
        except Exception as e:
            logging.error(f"Error during validation: {str(e)}")
            raise CustomException(e, __import__('sys'))
