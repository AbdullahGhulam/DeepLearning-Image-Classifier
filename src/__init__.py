"""
src/__init__.py

Initialize the image classification package.
"""

from .model import CustomCNN, SimpleResNet
from .dataset import ImageClassificationDataset, CombinedDataset
from .train import Trainer, evaluate_model

__version__ = "1.0.0"
__author__ = "AI/ML Team"

__all__ = [
    'CustomCNN',
    'SimpleResNet',
    'ImageClassificationDataset',
    'CombinedDataset',
    'Trainer',
    'evaluate_model'
]
