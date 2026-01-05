# Superstition Belief Prediction

A machine learning project that predicts task perception and superstitious behavior from participant verbal responses using fine-tuned transformer models (DeBERTa-v3).

## Problem Description

This project addresses the challenge of automatically classifying participants into three groups based on their verbal descriptions of a learning task:

- **Group 0**: Good participants who show superstitious behavior
- **Group 1**: Poor performing participants  
- **Group 2**: Good participants who don't show superstitious behavior

The model analyzes free-form text responses to survey questions about a pattern recognition task and predicts which group the participant belongs to. This can help researchers automatically screen and categorize participants based on their task perception and learning strategies.

**Use Case**: In cognitive neuroscience research, understanding how participants perceive learning tasks (whether they develop superstitious beliefs about random patterns vs. understanding true contingencies) is crucial for interpreting neural and behavioral data.

## Model Performance

- **Accuracy**: ~54-55% (vs. 33% random baseline)
- **ROC-AUC**: ~0.68
- **Architecture**: DeBERTa-v3-base with frozen layers (only classifier trained)
- **Training Data**: 234 text samples from survey responses

## Project Structure

```
superstition-prediction-project/
├── README.md                          # This file
├── notebook.ipynb                     # Jupyter notebook with full analysis
├── train.py                           # Training script
├── predict.py                         # Prediction API service
├── Pipfile                            # Pipenv dependencies
├── Pipfile.lock                       # Locked dependencies
├── Dockerfile                         # Docker container configuration
├── requirements.txt                   # Pip dependencies (alternative)
├── data/                              # Data directory
│   ├── Survey_PD_group_1.csv         # Group 0 data
│   ├── Survey_PD_group_2.csv         # Group 1 data
│   └── Survey_PD_group_3.csv         # Group 2 data
└── models/                            # Trained models directory
    └── best_model/                    # Saved best model
```

## Setup and Installation

### Prerequisites

- Python 3.8+
- pip or Pipenv
- Docker (optional, for containerized deployment)

### Option 1: Using Pipenv (Recommended)

```bash
# Install Pipenv if you don't have it
pip install pipenv

# Install dependencies
pipenv install

# Activate virtual environment
pipenv shell
```

### Option 2: Using pip

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 3: Using Docker

```bash
# Build the Docker image
docker build -t superstition-prediction .

# Run the container
docker run -p 9696:9696 superstition-prediction
```

## Data

Place your CSV files in the `data/` directory:
- `Survey_PD_group_1.csv` - Good participants with superstition
- `Survey_PD_group_2.csv` - Bad participants
- `Survey_PD_group_3.csv` - Good participants without superstition

Each CSV should have 3 columns (survey questions) with participant responses as rows.

## Training the Model

### Quick Start

```bash
# Train with default settings
python train.py

# Train with custom parameters
python train.py --epochs 10 --batch-size 4 --learning-rate 2e-5
```

### Training Options

```bash
python train.py --help

Options:
  --data-dir PATH           Path to data directory (default: ./data)
  --output-dir PATH         Path to save model (default: ./models/best_model)
  --epochs INT              Number of training epochs (default: 15)
  --batch-size INT          Training batch size (default: 4)
  --learning-rate FLOAT     Learning rate (default: 2e-5)
  --max-length INT          Max token length (default: 512)
  --test-size FLOAT         Test split ratio (default: 0.2)
```

The training script will:
1. Load and process the CSV data
2. Split into train/test sets (80/20)
3. Fine-tune DeBERTa-v3-base model
4. Use early stopping to prevent overfitting
5. Save the best model to `models/best_model/`
6. Print evaluation metrics (accuracy, ROC-AUC, F1, etc.)

## Running Predictions

### Option 1: REST API Service

Start the Flask web service:

```bash
python predict.py
```

The service will run on `http://localhost:9696`

#### API Endpoints

**Health Check**
```bash
curl http://localhost:9696/health
```

**Predict Single Text**
```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I thought it went well. I noticed clear patterns in which images were always correct."
  }'
```

Response:
```json
{
  "predicted_label": 0,
  "class_name": "Group 0: Good participants, show superstition",
  "confidence": 0.6234,
  "probabilities": {
    "Group 0": 0.6234,
    "Group 1": 0.2145,
    "Group 2": 0.1621
  }
}
```

**Predict Batch**
```bash
curl -X POST http://localhost:9696/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "I found patterns quickly.",
      "It was very confusing and random."
    ]
  }'
```

### Option 2: Command Line

```bash
# Predict single text
python predict.py --text "Your text here" --no-server

# Predict from file
python predict.py --input-file texts.txt --output-file predictions.json --no-server
```

### Option 3: Python Script

```python
from predict import load_model, predict_single

# Load model
model, tokenizer, device = load_model("./models/best_model")

# Make prediction
result = predict_single(
    "I thought the task was about finding patterns.",
    model, 
    tokenizer, 
    device
)

print(f"Prediction: {result['class_name']}")
print(f"Confidence: {result['confidence']:.3f}")
```

## Docker Deployment

### Build and Run Locally

```bash
# Build image
docker build -t superstition-prediction:latest .

# Run container
docker run -p 9696:9696 superstition-prediction:latest

# Test the service
curl http://localhost:9696/health
```

### Deploy to Cloud

#### AWS ECS / EC2

```bash
# Tag for ECR
docker tag superstition-prediction:latest <account-id>.dkr.ecr.<region>.amazonaws.com/superstition-prediction:latest

# Push to ECR
docker push <account-id>.dkr.ecr.<region>.amazonaws.com/superstition-prediction:latest

# Deploy using ECS task definition (see deployment section)
```

#### Google Cloud Run

```bash
# Build and push
gcloud builds submit --tag gcr.io/<project-id>/superstition-prediction

# Deploy
gcloud run deploy superstition-prediction \
  --image gcr.io/<project-id>/superstition-prediction \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

#### Heroku

```bash
# Login to Heroku
heroku login
heroku container:login

# Create app
heroku create superstition-prediction-app

# Push and release
heroku container:push web -a superstition-prediction-app
heroku container:release web -a superstition-prediction-app

# Open app
heroku open -a superstition-prediction-app
```

## Deployment Guide (Step-by-Step)

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed deployment instructions including:
- AWS deployment with ECS
- Google Cloud Run deployment  
- Heroku deployment
- Azure Container Instances
- Local Docker deployment

## Model Details

- **Base Model**: microsoft/deberta-v3-base
- **Task**: 3-class text classification
- **Fine-tuning**: Only classifier head trained (frozen transformer layers)
- **Max Sequence Length**: 512 tokens
- **Training Strategy**: Early stopping with 5-epoch patience
- **Regularization**: Weight decay 0.1, dropout 0.1

## Performance Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 54.3% |
| Macro F1 | 0.53 |
| Weighted ROC-AUC | 0.68 |
| Macro ROC-AUC | 0.66 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Group 0 (Good, superstition) | 0.67 | 0.54 | 0.60 |
| Group 1 (Bad) | 0.56 | 0.44 | 0.49 |
| Group 2 (Good, no superstition) | 0.61 | 0.52 | 0.56 |

## Limitations

- Small training dataset (~234 samples)
- Subjective nature of task perception makes classification inherently difficult
- Performance ceiling around 55-70% due to overlapping characteristics between groups
- Model may struggle with very short responses (<50 characters)

## Future Improvements

- [ ] Collect more training data
- [ ] Experiment with data augmentation techniques
- [ ] Try ensemble methods (combining multiple models)
- [ ] Fine-tune all transformer layers (not just classifier)
- [ ] Implement active learning to select most informative samples
- [ ] Add explainability (attention visualization, LIME/SHAP)

## Citation

If you use this project in your research, please cite:

```bibtex
@software{superstition_prediction_2025,
  title={Superstition Belief Prediction from Verbal Responses},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/superstition-prediction}
}
```

## License

MIT License - see LICENSE file for details

## Contact

For questions or collaborations, contact: your.email@example.com

## Acknowledgments

- HuggingFace Transformers library
- DeBERTa model by Microsoft
- Scikit-learn for evaluation metrics
