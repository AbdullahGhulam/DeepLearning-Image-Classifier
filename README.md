# Image Classification: Fruit & Tire Recognition

## Overview
Deep learning project using CNNs to classify fruit and tire images.

**Datasets**: From Kaggle
- [Fruit and Vegetable Recognition](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition) by Kritik Seth
- [Tire Texture Recognition](https://www.kaggle.com/datasets/jehanbhathena/tire-texture-image-recognition) by Jehan Bhathena

**License**: CC0 1.0 (Public Domain)

---

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Kaggle setup (optional, for auto-download):
```bash
mkdir ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

---

## Usage

Interactive notebook:
```bash
jupyter notebook notebooks/image_classification_clean.ipynb
```

Python code:
```python
from src.model import CustomCNN
from src.dataset import ImageClassificationDataset
from src.train import Trainer
```

---

## Model

**CustomCNN**: 3-layer CNN with batch normalization and dropout
- Input: 224×224 RGB images
- Layers: Conv(32) → Conv(64) → Conv(128) → Dense(256) → Output
- Training: Adam optimizer, cross-entropy loss, ReduceLROnPlateau scheduler

**Data Augmentation** (training only):
- Rotation, horizontal flips, color jitter
- Normalization: ImageNet statistics

---

## Project Structure

```
├── README.md
├── requirements.txt
├── .gitignore
├── data/README.md              # Kaggle setup instructions
├── notebooks/
│   └── image_classification_clean.ipynb
└── src/
    ├── model.py                # CNN architecture
    ├── dataset.py              # Custom Dataset classes
    ├── train.py                # Training pipeline
    └── utils.py                # Utilities
```

---

## Evaluation

Metrics: Accuracy, Precision, Recall, F1 Score, Confusion matrices

Expected performance: 85-92% accuracy (Fruits), 80-90% accuracy (Tires)

---

## Future Work

- Transfer learning (ResNet, EfficientNet)
- Model optimization (quantization)
- REST API deployment

---

**Status**: Ready for Portfolio

