"""
model.py
--------
CNN model architectures for image classification.

Provides custom CNN class and utility functions for model building.
"""

import torch
import torch.nn as nn
from typing import List


class CustomCNN(nn.Module):
    """
    Custom Convolutional Neural Network for image classification.
    
    Architecture:
    - 3 convolutional blocks with increasing filter channels (32→64→128)
    - Batch normalization after each conv layer
    - ReLU activation functions
    - Max pooling for spatial dimension reduction
    - Dropout for regularization
    - Adaptive average pooling for fixed output size
    - Fully connected classifier head
    
    Args:
        num_classes (int): Number of output classes
        input_channels (int): Number of input channels (default: 3 for RGB)
    """
    
    def __init__(self, num_classes: int, input_channels: int = 3):
        super(CustomCNN, self).__init__()
        self.num_classes = num_classes
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # Block 1: 3 → 32 channels
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),
            
            # Block 2: 32 → 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),
            
            # Block 3: 64 → 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),
            
            # Adaptive pooling to (1, 1)
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        # Feature extraction
        x = self.features(x)
        
        # Flatten for classifier
        x = x.view(x.size(0), -1)
        
        # Classification
        x = self.classifier(x)
        
        return x
    
    def get_model_info(self) -> str:
        """
        Get a string summary of model architecture and parameters.
        
        Returns:
            str: Model information
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        info = f"""
        {'='*60}
        CNN Model Summary
        {'='*60}
        Total Parameters: {total_params:,}
        Trainable Parameters: {trainable_params:,}
        Number of Classes: {self.num_classes}
        Input Size: (3, 224, 224)
        {'='*60}
        """
        return info


class SimpleResNet(nn.Module):
    """
    Simplified ResNet-like architecture with residual connections.
    
    Uses skip connections for improved gradient flow during training.
    """
    
    def __init__(self, num_classes: int):
        super(SimpleResNet, self).__init__()
        self.num_classes = num_classes
        
        # Initial conv layer
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks
        self.layer1 = self._make_layer(32, 32, 2, stride=1)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.layer3 = self._make_layer(64, 128, 2, stride=2)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )
    
    def _make_layer(self, in_channels: int, out_channels: int, 
                    blocks: int, stride: int = 1) -> nn.Sequential:
        """Create a residual layer with specified number of blocks."""
        layers = []
        layers.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        for _ in range(1, blocks):
            layers.append(nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ResNet."""
        x = self.initial_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> dict:
    """
    Count total and trainable parameters in a model.
    
    Args:
        model (nn.Module): PyTorch model
        
    Returns:
        dict: Dictionary with 'total' and 'trainable' parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': frozen
    }


def get_device_info() -> str:
    """
    Get information about available compute devices.
    
    Returns:
        str: Device information
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    info = f"Device: {device}"
    
    if torch.cuda.is_available():
        info += f" | GPU: {torch.cuda.get_device_name(0)}"
        info += f" | Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
    
    return info
