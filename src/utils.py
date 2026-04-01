"""
utils.py
--------
Utility functions for image classification pipeline.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)
from typing import List, Dict, Tuple
import torch


def compute_metrics(predictions: List[int], labels: List[int],
                   class_names: List[str]) -> Dict:
    """
    Compute classification metrics.
    """
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average='macro')
    weighted_f1 = f1_score(labels, predictions, average='weighted')
    
    # Per-class metrics
    precision = precision_score(labels, predictions, average=None, zero_division=0)
    recall = recall_score(labels, predictions, average=None, zero_division=0)
    f1 = f1_score(labels, predictions, average=None, zero_division=0)
    
    metrics = {
        'overall_accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'per_class': {}
    }
    
    for i, class_name in enumerate(class_names):
        if i < len(precision):
            metrics['per_class'][class_name] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i])
            }
    
    return metrics


def plot_confusion_matrix(predictions: List[int], labels: List[int],
                         class_names: List[str], figsize: Tuple = (10, 8)) -> plt.Figure:
    """
    Plot confusion matrix.
    """
    cm = confusion_matrix(labels, predictions, labels=range(len(class_names)))
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    return fig


def plot_training_history(history: Dict, figsize: Tuple = (14, 5)) -> plt.Figure:
    """
    Plot training and validation curves.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title('Loss Over Epochs', fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', marker='s', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy', fontsize=11)
    axes[1].set_title('Accuracy Over Epochs', fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Training Results', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def denormalize_image(image: np.ndarray, mean: List[float] = None,
                      std: List[float] = None) -> np.ndarray:
    """
    Denormalize image for visualization.
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]
    
    # Convert from CHW to HWC if needed
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    
    # Denormalize
    image = (image * np.array(std)) + np.array(mean)
    image = np.clip(image, 0, 1)
    
    return image


def get_prediction_confidence(model: torch.nn.Module, image: torch.Tensor,
                             class_names: List[str],
                             device: torch.device) -> Tuple[str, float]:
    """
    Get model prediction and confidence for a single image.
    """
    model.eval()
    
    with torch.no_grad():
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(device)
        output = model(image)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted_idx.item()]
    confidence_score = confidence.item()
    
    return predicted_class, confidence_score
    
    return predicted_class, confidence_score
