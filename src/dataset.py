"""
dataset.py
----------
Custom PyTorch Dataset classes for image classification.

Provides flexible dataset loading for folder-based image classification tasks.
"""

import os
import glob
from typing import Optional, Callable, Dict, List, Tuple
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class ImageClassificationDataset(Dataset):
    """
    Custom PyTorch Dataset for folder-based image classification.
    
    Expects folder structure:
        root_dir/
            class1/
                image1.jpg
                image2.jpg
                ...
            class2/
                image3.jpg
                ...
    
    Args:
        root_dir (str): Path to root directory containing class folders
        transform (callable): Optional transforms to apply to images
        max_samples_per_class (int, optional): Maximum samples per class (for testing/balancing)
    """
    
    def __init__(self, root_dir: str, transform: Optional[Callable] = None, 
                 max_samples_per_class: Optional[int] = None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Supported image extensions
        self.image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff'}
        
        # Discover classes from folder names
        self.classes = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        
        if not self.classes:
            raise ValueError(f"No class folders found in {root_dir}")
        
        # Create mapping from class name to index
        self.class_to_idx: Dict[str, int] = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class: Dict[int, str] = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        # Collect all image paths and labels
        self.image_paths: List[str] = []
        self.labels: List[int] = []
        
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            # Find all image files in class directory
            img_files = []
            for ext in self.image_extensions:
                pattern = os.path.join(class_dir, f"*{ext}")
                img_files.extend(glob.glob(pattern, recursive=False))
                # Also check uppercase extension
                pattern_upper = os.path.join(class_dir, f"*{ext.upper()}")
                img_files.extend(glob.glob(pattern_upper, recursive=False))
            
            # Remove duplicates
            img_files = list(set(img_files))
            
            # Limit samples if specified
            if max_samples_per_class and len(img_files) > max_samples_per_class:
                img_files = img_files[:max_samples_per_class]
            
            # Add to dataset lists
            for img_path in img_files:
                self.image_paths.append(img_path)
                self.labels.append(class_idx)
        
        if not self.image_paths:
            raise ValueError(f"No images found in {root_dir}")
    
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Load and return a single sample.
        
        Args:
            idx (int): Index of the sample to load
            
        Returns:
            tuple: (image, label) where image is a tensor and label is an int
        """
        try:
            # Load image
            image_path = self.image_paths[idx]
            image = Image.open(image_path).convert('RGB')
            label = self.labels[idx]
            
            # Apply transforms if provided
            if self.transform:
                image = self.transform(image)
            
            return image, label
        
        except Exception as e:
            print(f"Warning: Error loading image {self.image_paths[idx]}: {e}")
            # Return a blank black image and label on error
            return torch.zeros(3, 224, 224), self.labels[idx]
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        Get the number of samples per class.
        
        Returns:
            dict: Class names mapped to sample counts
        """
        distribution = {}
        for class_name in self.classes:
            count = self.labels.count(self.class_to_idx[class_name])
            distribution[class_name] = count
        return distribution
    
    def get_statistics(self) -> str:
        """
        Get dataset statistics as a formatted string.
        
        Returns:
            str: Formatted statistics
        """
        distribution = self.get_class_distribution()
        total_samples = len(self)
        num_classes = len(self.classes)
        
        stats = f"\n{'='*60}\nDataset Statistics\n{'='*60}\n"
        stats += f"Total Samples: {total_samples}\n"
        stats += f"Number of Classes: {num_classes}\n"
        stats += f"Average Samples per Class: {total_samples / num_classes:.1f}\n\n"
        stats += "Class Distribution:\n"
        
        for class_name, count in sorted(distribution.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_samples) * 100
            stats += f"  {class_name:.<30} {count:>5} ({percentage:>5.1f}%)\n"
        
        stats += f"{'='*60}\n"
        return stats


class CombinedDataset(Dataset):
    """
    Combines multiple datasets with different class labels.
    
    Useful for training a unified model across different object categories
    (e.g., combining Fruit and Tire datasets).
    
    Args:
        datasets (List[Dataset]): List of dataset objects
        class_offset (List[int]): Label offsets for each dataset
    """
    
    def __init__(self, datasets: List[ImageClassificationDataset]):
        self.datasets = datasets
        
        # Calculate label offsets
        self.class_offsets = [0]
        for i in range(len(datasets) - 1):
            offset = self.class_offsets[-1] + len(datasets[i].classes)
            self.class_offsets.append(offset)
        
        # Create combined class mapping
        self.classes = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
        idx = 0
        for ds_idx, dataset in enumerate(datasets):
            for class_name in dataset.classes:
                full_class_name = f"{dataset.__class__.__name__}_{class_name}"
                self.classes.append(full_class_name)
                self.class_to_idx[full_class_name] = idx
                self.idx_to_class[idx] = full_class_name
                idx += 1
        
        # Calculate cumulative sizes
        self.cumulative_sizes = []
        total = 0
        for dataset in datasets:
            total += len(dataset)
            self.cumulative_sizes.append(total)
    
    def __len__(self) -> int:
        """Return total number of samples across all datasets."""
        return self.cumulative_sizes[-1]
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get sample from appropriate dataset."""
        # Find which dataset this index belongs to
        dataset_idx = 0
        for i, cumsum in enumerate(self.cumulative_sizes):
            if idx < cumsum:
                dataset_idx = i
                break
        
        # Find local index within that dataset
        if dataset_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        
        # Get sample and adjust label
        image, label = self.datasets[dataset_idx][local_idx]
        adjusted_label = label + self.class_offsets[dataset_idx]
        
        return image, adjusted_label
