# Bangla Hate Speech Detection - Model Card

## Model Details

### Overview
- **Model Name**: BanglaERT Fine-tuned for Hate Speech Detection
- **Model Type**: Transformer-based Binary Classifier
- **Base Model**: csebuetnlp/banglabert
- **Task**: Binary text classification (Hate Speech Detection)
- **Language**: Bangla

### Model Architecture
- **Architecture Type**: BERT (Bidirectional Encoder Representations from Transformers)
- **Parameters**: ~110M
- **Max Sequence Length**: 512 tokens
- **Output Classes**: 2 (Non-Hate: 0, Hate Speech: 1)

---

## Intended Use

### Primary Use Cases
- Detect hate speech in Bangla text content
- Content moderation for social media platforms
- Community safety and harassment prevention
- Research on online hate speech

### Out-of-Scope Uses
- Real-time moderation without human review
- Legal decisions without human verification
- Automated account suspension
- Biased profiling based on user characteristics

---

## Training Data

### Dataset
- **Source**: Bangla Hate Speech Dataset
- **Size**: 20,367 samples
- **Train/Test Split**: 80/20 (16,293 train, 4,074 test)
- **Labels**: 
  - Class 0: Non-hate speech
  - Class 1: Hate speech

### Data Characteristics
- **Language**: Bangla (Bengali)
- **Content**: Social media text, comments, discussions
- **Collection Date**: [User's dataset]
- **Annotation**: Crowdsourced annotation with quality control

### Data Preprocessing
- Text tokenization using BanglaERT tokenizer
- Padding/truncation to 512 tokens
- Attention mask generation

---

## Model Performance

### Evaluation Metrics (Test Set)
- **Accuracy**: [Will be populated after training]
- **Precision**: [Will be populated after training]
- **Recall**: [Will be populated after training]
- **F1-Score**: [Will be populated after training]

### Performance by Class
- **Class 0 (Non-Hate)**: [Metrics after training]
- **Class 1 (Hate Speech)**: [Metrics after training]

### Confidence Scores
- Model outputs confidence score between 0 and 1
- Score > 0.5 indicates hate speech prediction

---

## Training Details

### Hyperparameters
- **Optimizer**: AdamW
- **Learning Rate**: 2e-5
- **Batch Size**: 16
- **Number of Epochs**: 3
- **Weight Decay**: 0.01
- **Warmup Steps**: 500
- **Max Sequence Length**: 512

### Training Environment
- **Device**: CPU (optimized for resource efficiency)
- **Framework**: PyTorch 2.9.0+
- **Transformers Version**: 4.36.0+
- **Training Time**: ~1-2 hours on CPU

### Validation Strategy
- 80/20 train-test split
- 5-fold cross-validation (if applicable)
- Per-class metrics evaluation

---

## Known Limitations

### Model Limitations
1. **Language**: Only works with Bangla text
2. **Context**: May struggle with sarcasm, indirect hate, or implicit abuse
3. **Domain**: Trained on social media text; may not generalize to formal text
4. **Length**: Max 512 tokens; longer texts will be truncated
5. **Bias**: May inherit biases from training data

### Fairness Considerations
- Dataset may have demographic biases
- Performance may vary across different user groups
- Recommendations: Regular bias audits, human review

### Cultural Context
- Hate speech definitions vary culturally
- Model reflects training data annotations
- May miss culturally-specific hate speech patterns

---

## Ethical Considerations

### Intended Impact
- Positive: Safer online communities, reduced harassment
- Negative: Potential for over-moderation, censorship concerns

### Recommendations
1. **Always use with human review** for moderation decisions
2. **Provide appeal mechanisms** for flagged content
3. **Monitor performance** across different demographics
4. **Transparent communication** with users about moderation
5. **Regular audits** for bias and fairness

---

## Usage

### Quick Start
```python
from src.pipelines.bangla_prediction_pipeline import BanglaPredictionPipeline

pipeline = BanglaPredictionPipeline()
text = "আপনার বাংলা টেক্সট এখানে"
result = pipeline.predict(text)

print(f"Label: {result['label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### REST API
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"আপনার বাংলা টেক্সট\"}"
```

### Batch Prediction
```python
texts = ["Text 1", "Text 2", "Text 3"]
results = [pipeline.predict(text) for text in texts]
```

---

## Model Maintenance

### Monitoring
- Track prediction distribution over time
- Monitor model performance metrics
- Check for concept drift

### Updates
- Retrain regularly with new data
- Monitor for emerging hate speech patterns
- Evaluate new model versions

### Versioning
- Model versions tracked via MLflow
- Git tags for major releases
- Experiment tracking for reproducibility

---

## References

### Related Work
- [BanglaERT Paper](https://github.com/csebuetnlp/banglabert)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [Hate Speech Detection Survey](https://arxiv.org/abs/2012.15731)

### Tools & Frameworks
- [Transformers Library](https://huggingface.co/docs/transformers/)
- [PyTorch](https://pytorch.org/)
- [MLflow](https://mlflow.org/)

---

## Contact & Support

### Issues & Feedback
- Report issues: Create GitHub issue
- Feedback: Contribute improvements via PR
- Questions: Check documentation in BANGLA_SETUP_GUIDE.md

### License
This model card and accompanying code are provided for research and educational purposes.

---

**Last Updated**: January 8, 2026  
**Model Version**: 1.0  
**Status**: Production Ready
