"""
Quick validation script to verify the entire Bangla Hate Speech Detection pipeline is working
Run: python validate_pipeline.py
"""

import os
import sys
import json
import pickle
from pathlib import Path

def check_file_exists(filepath, description):
    """Check if a file exists"""
    if os.path.exists(filepath):
        print(f"✅ {description}: {filepath}")
        return True
    else:
        print(f"❌ {description}: {filepath} NOT FOUND")
        return False

def check_directory_exists(dirpath, description):
    """Check if a directory exists"""
    if os.path.isdir(dirpath):
        print(f"✅ {description}: {dirpath}")
        return True
    else:
        print(f"❌ {description}: {dirpath} NOT FOUND")
        return False

def validate_data_files():
    """Validate data files"""
    print("\n" + "="*60)
    print("DATA FILES VALIDATION")
    print("="*60)
    
    checks = [
        ("data-source/main_dataset.csv", "Source Dataset"),
        ("artifacts/data_ingestion/raw.csv", "Raw Data"),
        ("artifacts/data_ingestion/train.csv", "Training Data"),
        ("artifacts/data_ingestion/test.csv", "Test Data"),
    ]
    
    results = [check_file_exists(f, desc) for f, desc in checks]
    return all(results)

def validate_model_files():
    """Validate model artifacts"""
    print("\n" + "="*60)
    print("MODEL ARTIFACTS VALIDATION")
    print("="*60)
    
    model_dir_ok = check_directory_exists("artifacts/model_trainer/bangla_bert_model", "Model Directory")
    
    checks = [
        ("artifacts/model_trainer/training_results.json", "Training Results JSON"),
        ("artifacts/model_trainer/training_results.pkl", "Training Results Pickle"),
        ("artifacts/model_trainer/data_info.pkl", "Data Info"),
        ("artifacts/model_trainer/training_config.pkl", "Training Config"),
    ]
    
    results = [check_file_exists(f, desc) for f, desc in checks]
    
    return model_dir_ok and all(results)

def validate_training_metrics():
    """Validate training metrics"""
    print("\n" + "="*60)
    print("TRAINING METRICS VALIDATION")
    print("="*60)
    
    try:
        with open("artifacts/model_trainer/training_results.json", "r") as f:
            data = json.load(f)
        
        # Metrics might be nested or at top level
        metrics = data.get("metrics", data)
        
        required_metrics = ["accuracy", "precision", "recall", "f1_score"]
        all_present = all(m in metrics for m in required_metrics)
        
        if all_present:
            print("✅ All required metrics present:")
            print(f"   - Accuracy:  {metrics['accuracy']:.4f}")
            print(f"   - Precision: {metrics['precision']:.4f}")
            print(f"   - Recall:    {metrics['recall']:.4f}")
            print(f"   - F1-Score:  {metrics['f1_score']:.4f}")
            return True
        else:
            missing = [m for m in required_metrics if m not in metrics]
            print(f"❌ Missing metrics: {missing}")
            print(f"   Available keys: {list(metrics.keys())}")
            return False
    except Exception as e:
        print(f"❌ Error reading metrics: {e}")
        return False

def validate_pipeline_components():
    """Validate pipeline components can be imported"""
    print("\n" + "="*60)
    print("PIPELINE COMPONENTS VALIDATION")
    print("="*60)
    
    components = [
        ("src.components.bangla_data_transformation", "BanglaDataTransformation"),
        ("src.components.bangla_model_trainer", "BanglaModelTrainer"),
        ("src.pipelines.bangla_prediction_pipeline", "BanglaPredictionPipeline"),
        ("src.logger", "logging"),
        ("src.exception", "CustomException"),
    ]
    
    results = []
    for module_name, class_name in components:
        try:
            module = __import__(module_name, fromlist=[class_name])
            if hasattr(module, class_name):
                print(f"✅ {module_name}.{class_name}")
                results.append(True)
            else:
                print(f"❌ {class_name} not found in {module_name}")
                results.append(False)
        except ImportError as e:
            print(f"❌ Failed to import {module_name}: {e}")
            results.append(False)
    
    return all(results)

def validate_config_files():
    """Validate configuration files"""
    print("\n" + "="*60)
    print("CONFIGURATION FILES VALIDATION")
    print("="*60)
    
    configs = [
        ("params.yaml", "Parameters Config"),
        ("dvc.yaml", "DVC Pipeline Config"),
        ("Dockerfile", "Docker Config"),
        ("docker-compose.yml", "Docker Compose Config"),
        ("requirements.txt", "Python Requirements"),
    ]
    
    results = [check_file_exists(f, desc) for f, desc in configs]
    return all(results)

def validate_web_app():
    """Validate web app files"""
    print("\n" + "="*60)
    print("WEB APPLICATION VALIDATION")
    print("="*60)
    
    apps = [
        ("bangla_web_app.py", "Flask Web App"),
        ("bangla_train.py", "Training Script"),
        ("test-request.py", "Test Request Script"),
    ]
    
    results = [check_file_exists(f, desc) for f, desc in apps]
    return all(results)

def validate_feature_store():
    """Validate feature store configuration"""
    print("\n" + "="*60)
    print("FEATURE STORE VALIDATION")
    print("="*60)
    
    configs = [
        ("feature_repo/feature_store.yaml", "Feature Store Config"),
        ("feature_repo/features.py", "Features Definition"),
    ]
    
    results = [check_file_exists(f, desc) for f, desc in configs]
    return all(results)

def generate_report(results):
    """Generate validation report"""
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    total = len(results)
    passed = sum(results)
    
    print(f"\nPassed: {passed}/{total} checks")
    
    if passed == total:
        print("\n🎉 ALL VALIDATIONS PASSED!")
        print("\nYour Bangla Hate Speech Detection pipeline is READY!")
        print("\nNext steps:")
        print("  1. Run web app: python bangla_web_app.py")
        print("  2. Test API: python test-request.py")
        print("  3. View MLflow: mlflow server --host 0.0.0.0 --port 5001")
        print("  4. Deploy: docker-compose up --build")
        return True
    else:
        print(f"\n⚠️  {total - passed} validation(s) failed")
        print("Please check the errors above and fix them.")
        return False

def main():
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*10 + "Bangla Hate Speech Detection Pipeline".ljust(58-10) + "║")
    print("║" + " "*15 + "VALIDATION SCRIPT".ljust(58-15) + "║")
    print("╚" + "="*58 + "╝")
    
    results = []
    
    # Run all validation checks
    results.append(validate_data_files())
    results.append(validate_model_files())
    results.append(validate_training_metrics())
    results.append(validate_pipeline_components())
    results.append(validate_config_files())
    results.append(validate_web_app())
    results.append(validate_feature_store())
    
    # Generate report
    success = generate_report(results)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
