#!/usr/bin/env python3
"""
Prediction service for Superstition Belief Prediction model.

This script loads a trained model and serves predictions via a Flask REST API.
"""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Initialize Flask app
app = Flask(__name__)

# Global variables for model, tokenizer, and device
model = None
tokenizer = None
device = None
class_names = [
    'Group 0: Good participants, show superstition',
    'Group 1: Bad participants',
    'Group 2: Good participants, no superstition'
]


def load_model(model_path):
    """
    Load trained model and tokenizer.
    
    Args:
        model_path: Path to saved model directory
        
    Returns:
        tuple: (model, tokenizer, device)
    """
    print(f"Loading model from {model_path}...")
    
    # Check if model exists
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Move to appropriate device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded successfully!")
    print(f"  Using device: {device}")
    
    return model, tokenizer, device


def predict_single(text, model, tokenizer, device, max_length=512):
    """
    Predict task perception group for a single text.
    
    Args:
        text: Input text string
        model: Loaded model
        tokenizer: Loaded tokenizer
        device: torch device
        max_length: Maximum sequence length
        
    Returns:
        Dictionary with prediction results
    """
    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True
    )
    
    # Move to device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    
    # Get probabilities
    probs = softmax(logits.cpu().numpy(), axis=1)[0]
    predicted_label = int(np.argmax(probs))
    
    return {
        'predicted_label': predicted_label,
        'class_name': class_names[predicted_label],
        'confidence': float(probs[predicted_label]),
        'probabilities': {
            'Group 0': float(probs[0]),
            'Group 1': float(probs[1]),
            'Group 2': float(probs[2])
        }
    }


def predict_batch(texts, model, tokenizer, device, max_length=512, batch_size=8):
    """
    Predict for multiple texts efficiently.
    
    Args:
        texts: List of input text strings
        model: Loaded model
        tokenizer: Loaded tokenizer
        device: torch device
        max_length: Maximum sequence length
        batch_size: Batch size for processing
        
    Returns:
        List of prediction dictionaries
    """
    results = []
    
    # Process in batches
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        
        # Tokenize batch
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Get probabilities
        probs = softmax(logits.cpu().numpy(), axis=1)
        predicted_labels = np.argmax(probs, axis=1)
        
        # Format results
        for j, (text, pred_label, prob) in enumerate(zip(batch_texts, predicted_labels, probs)):
            results.append({
                'text': text,
                'predicted_label': int(pred_label),
                'class_name': class_names[pred_label],
                'confidence': float(prob[pred_label]),
                'probabilities': {
                    'Group 0': float(prob[0]),
                    'Group 1': float(prob[1]),
                    'Group 2': float(prob[2])
                }
            })
    
    return results


# Flask API endpoints

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    """
    Predict endpoint for single text.
    
    Expected JSON input:
    {
        "text": "Your text here"
    }
    """
    try:
        data = request.get_json()
        
        if 'text' not in data:
            return jsonify({'error': 'Missing "text" field in request'}), 400
        
        text = data['text']
        
        if not text or len(text) < 10:
            return jsonify({'error': 'Text too short (minimum 10 characters)'}), 400
        
        # Make prediction
        result = predict_single(text, model, tokenizer, device)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_batch', methods=['POST'])
def predict_batch_endpoint():
    """
    Predict endpoint for batch of texts.
    
    Expected JSON input:
    {
        "texts": ["Text 1", "Text 2", ...]
    }
    """
    try:
        data = request.get_json()
        
        if 'texts' not in data:
            return jsonify({'error': 'Missing "texts" field in request'}), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({'error': '"texts" must be a list'}), 400
        
        if len(texts) == 0:
            return jsonify({'error': 'Empty texts list'}), 400
        
        if len(texts) > 100:
            return jsonify({'error': 'Maximum 100 texts per batch'}), 400
        
        # Make predictions
        results = predict_batch(texts, model, tokenizer, device)
        
        return jsonify({'predictions': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/', methods=['GET'])
def index():
    """Root endpoint with API documentation."""
    return jsonify({
        'name': 'Superstition Belief Prediction API',
        'version': '1.0',
        'endpoints': {
            '/health': 'GET - Health check',
            '/predict': 'POST - Predict single text',
            '/predict_batch': 'POST - Predict batch of texts'
        },
        'examples': {
            'predict': {
                'url': '/predict',
                'method': 'POST',
                'body': {
                    'text': 'I thought it went well. I noticed clear patterns.'
                }
            },
            'predict_batch': {
                'url': '/predict_batch',
                'method': 'POST',
                'body': {
                    'texts': [
                        'I found patterns quickly.',
                        'It was very confusing.'
                    ]
                }
            }
        }
    })


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Serve Superstition Belief Prediction Model"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./models/best_model",
        help="Path to trained model directory"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to run the server on"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9696,
        help="Port to run the server on"
    )
    parser.add_argument(
        "--no-server",
        action="store_true",
        help="Don't start server (for CLI prediction only)"
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Text to predict (CLI mode)"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        help="File with texts to predict (one per line)"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        help="Output file for predictions (JSON)"
    )
    
    return parser.parse_args()


def main():
    """Main function."""
    args = parse_args()
    
    # Load model
    global model, tokenizer, device
    model, tokenizer, device = load_model(args.model_path)
    
    # CLI mode
    if args.no_server:
        if args.text:
            # Single text prediction
            print("\nPredicting...")
            result = predict_single(args.text, model, tokenizer, device)
            print(f"\nText: {args.text}")
            print(f"\nPrediction: {result['class_name']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"\nAll probabilities:")
            for group, prob in result['probabilities'].items():
                print(f"  {group}: {prob:.3f}")
        
        elif args.input_file:
            # Batch prediction from file
            print(f"\nReading texts from {args.input_file}...")
            with open(args.input_file, 'r') as f:
                texts = [line.strip() for line in f if line.strip()]
            
            print(f"Predicting {len(texts)} texts...")
            results = predict_batch(texts, model, tokenizer, device)
            
            if args.output_file:
                with open(args.output_file, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"\n✓ Predictions saved to {args.output_file}")
            else:
                print("\nResults:")
                for i, result in enumerate(results, 1):
                    print(f"\n{i}. Text: {result['text'][:60]}...")
                    print(f"   Prediction: {result['class_name']}")
                    print(f"   Confidence: {result['confidence']:.3f}")
        
        else:
            print("Error: Specify --text or --input-file for CLI mode")
            return
    
    else:
        # Server mode
        print("\n" + "=" * 70)
        print("SUPERSTITION BELIEF PREDICTION API")
        print("=" * 70)
        print(f"\nStarting server on http://{args.host}:{args.port}")
        print("\nAvailable endpoints:")
        print(f"  - GET  http://{args.host}:{args.port}/health")
        print(f"  - POST http://{args.host}:{args.port}/predict")
        print(f"  - POST http://{args.host}:{args.port}/predict_batch")
        print("\nPress CTRL+C to stop the server\n")
        
        app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
