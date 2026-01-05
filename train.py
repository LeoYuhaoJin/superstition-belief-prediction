#!/usr/bin/env python3
"""
Training script for Superstition Belief Prediction model.

This script loads survey data, processes it, and fine-tunes a DeBERTa-v3 model
to classify participants into three groups based on their task perception.
"""

import argparse
import os
import json
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from scipy.special import softmax


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Superstition Belief Prediction Model"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory containing CSV data files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/best_model",
        help="Directory to save trained model"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="microsoft/deberta-v3-base",
        help="Pre-trained model name from HuggingFace"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size ratio"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="Weight decay for regularization"
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5,
        help="Early stopping patience (epochs)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_survey_data(data_dir):
    """
    Load survey data from CSV files.
    
    Args:
        data_dir: Directory containing the CSV files
        
    Returns:
        tuple: (group1_df, group2_df, group3_df)
    """
    data_dir = Path(data_dir)
    
    group1_path = data_dir / "Survey_PD_group_1.csv"
    group2_path = data_dir / "Survey_PD_group_2.csv"
    group3_path = data_dir / "Survey_PD_group_3.csv"
    
    # Check if files exist
    for path in [group1_path, group2_path, group3_path]:
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
    
    group1_df = pd.read_csv(group1_path)
    group2_df = pd.read_csv(group2_path)
    group3_df = pd.read_csv(group3_path)
    
    print(f"✓ Loaded data:")
    print(f"  Group 1 (Good, superstition): {len(group1_df)} participants")
    print(f"  Group 2 (Bad): {len(group2_df)} participants")
    print(f"  Group 3 (Good, no superstition): {len(group3_df)} participants")
    
    return group1_df, group2_df, group3_df


def process_survey_data(df, label):
    """
    Process survey dataframe by treating each answer as a separate training sample.
    
    Args:
        df: DataFrame with participants as rows and questions as columns
        label: The group label (0, 1, or 2)
    
    Returns:
        List of dictionaries with 'text' and 'label'
    """
    data = []
    
    for idx, row in df.iterrows():
        for col in df.columns:
            answer = str(row[col]).strip()
            # Skip empty or NaN answers
            if answer and answer != 'nan' and len(answer) > 10:
                data.append({
                    'text': answer,
                    'label': label
                })
    
    return data


def prepare_dataset(data_dir, test_size=0.2, seed=42):
    """
    Load and prepare dataset for training.
    
    Args:
        data_dir: Directory containing CSV files
        test_size: Ratio of test set
        seed: Random seed
        
    Returns:
        tuple: (train_dataset, test_dataset, class_names)
    """
    # Load data
    group1_df, group2_df, group3_df = load_survey_data(data_dir)
    
    # Process each group
    group1_data = process_survey_data(group1_df, label=0)
    group2_data = process_survey_data(group2_df, label=1)
    group3_data = process_survey_data(group3_df, label=2)
    
    # Combine all data
    all_data = group1_data + group2_data + group3_data
    
    print(f"\n✓ Processed data:")
    print(f"  Group 0 samples: {len(group1_data)}")
    print(f"  Group 1 samples: {len(group2_data)}")
    print(f"  Group 2 samples: {len(group3_data)}")
    print(f"  Total samples: {len(all_data)}")
    
    # Convert to DataFrame
    data_df = pd.DataFrame(all_data)
    
    # Split into train/test
    train_df, test_df = train_test_split(
        data_df,
        test_size=test_size,
        random_state=seed,
        stratify=data_df['label']
    )
    
    print(f"\n✓ Train/test split:")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")
    
    # Convert to HuggingFace datasets
    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))
    
    class_names = [
        'Group 0: Good participants, show superstition',
        'Group 1: Bad participants',
        'Group 2: Good participants, no superstition'
    ]
    
    return train_dataset, test_dataset, class_names


def compute_metrics(eval_pred):
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        eval_pred: Tuple of (logits, labels)
        
    Returns:
        Dictionary of metrics
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    # Basic accuracy
    accuracy = accuracy_score(labels, predictions)
    
    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, predictions, average='macro', zero_division=0
    )
    
    # ROC-AUC
    try:
        probabilities = softmax(logits, axis=1)
        roc_auc = roc_auc_score(
            labels,
            probabilities,
            multi_class='ovr',
            average='weighted'
        )
        roc_auc_macro = roc_auc_score(
            labels,
            probabilities,
            multi_class='ovr',
            average='macro'
        )
    except:
        roc_auc = 0.0
        roc_auc_macro = 0.0
    
    return {
        'accuracy': accuracy,
        'precision_weighted': precision,
        'recall_weighted': recall,
        'f1_weighted': f1,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'roc_auc_weighted': roc_auc,
        'roc_auc_macro': roc_auc_macro
    }


def train_model(args):
    """
    Main training function.
    
    Args:
        args: Command line arguments
    """
    print("=" * 70)
    print("SUPERSTITION BELIEF PREDICTION - MODEL TRAINING")
    print("=" * 70)
    
    # Set seed
    set_seed(args.seed)
    
    # Prepare dataset
    print("\n1. Loading and preparing dataset...")
    train_dataset, test_dataset, class_names = prepare_dataset(
        args.data_dir,
        test_size=args.test_size,
        seed=args.seed
    )
    
    # Load tokenizer and model
    print(f"\n2. Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3
    )
    
    # Freeze all layers except classifier
    print("   Freezing transformer layers...")
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    
    # Tokenize datasets
    print("\n3. Tokenizing datasets...")
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=args.max_length
        )
    
    tokenized_train = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=['text']
    )
    tokenized_test = test_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=['text']
    )
    
    # Training arguments
    print("\n4. Configuring training...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        logging_dir=f'{args.output_dir}/logs',
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=2,
        report_to="none",
        seed=args.seed
    )
    
    # Create trainer
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
    )
    
    # Train
    print("\n5. Training model...")
    print("   This may take several minutes...\n")
    train_result = trainer.train()
    
    print(f"\n✓ Training complete!")
    print(f"  Training time: {train_result.metrics['train_runtime']:.2f} seconds")
    print(f"  Final training loss: {train_result.metrics['train_loss']:.4f}")
    
    # Evaluate on test set
    print("\n6. Evaluating on test set...")
    test_results = trainer.evaluate()
    
    print("\n" + "=" * 70)
    print("TEST SET PERFORMANCE")
    print("=" * 70)
    print(f"Accuracy: {test_results['eval_accuracy']:.4f}")
    print(f"\nWeighted Metrics:")
    print(f"  Precision: {test_results['eval_precision_weighted']:.4f}")
    print(f"  Recall: {test_results['eval_recall_weighted']:.4f}")
    print(f"  F1-Score: {test_results['eval_f1_weighted']:.4f}")
    print(f"  ROC-AUC: {test_results['eval_roc_auc_weighted']:.4f}")
    print(f"\nMacro Metrics:")
    print(f"  Precision: {test_results['eval_precision_macro']:.4f}")
    print(f"  Recall: {test_results['eval_recall_macro']:.4f}")
    print(f"  F1-Score: {test_results['eval_f1_macro']:.4f}")
    print(f"  ROC-AUC: {test_results['eval_roc_auc_macro']:.4f}")
    
    # Save model
    print(f"\n7. Saving model to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    # Save training config
    config = {
        'model_name': args.model_name,
        'num_labels': 3,
        'class_names': class_names,
        'max_length': args.max_length,
        'test_accuracy': float(test_results['eval_accuracy']),
        'test_roc_auc': float(test_results['eval_roc_auc_weighted']),
        'training_args': vars(args)
    }
    
    config_path = Path(args.output_dir) / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"   ✓ Model saved successfully!")
    print(f"   ✓ Configuration saved to {config_path}")
    
    # Get predictions for confusion matrix
    predictions_output = trainer.predict(tokenized_test)
    predictions = np.argmax(predictions_output.predictions, axis=-1)
    true_labels = predictions_output.label_ids
    
    # Print confusion matrix
    cm = confusion_matrix(true_labels, predictions)
    print("\n" + "=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)
    print("\nTrue labels (rows) vs Predicted labels (columns):")
    print(f"{'':20} Group 0   Group 1   Group 2")
    for i, row in enumerate(cm):
        print(f"Group {i:15} {row[0]:7d}   {row[1]:7d}   {row[2]:7d}")
    
    # Classification report
    print("\n" + "=" * 70)
    print("DETAILED CLASSIFICATION REPORT")
    print("=" * 70)
    print(classification_report(
        true_labels,
        predictions,
        target_names=class_names,
        digits=4
    ))
    
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nModel saved to: {args.output_dir}")
    print(f"Use predict.py to make predictions with the trained model.")


if __name__ == "__main__":
    args = parse_args()
    train_model(args)
