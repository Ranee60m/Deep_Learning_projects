# MNIST Digit Recognition — Basic CNN

A Convolutional Neural Network implemented from scratch
using PyTorch for handwritten digit recognition.

## Dataset

- Dataset: MNIST
- Classes: 10 (0–9)
- Input Size: 28 × 28 Grayscale
- Training Samples: 54,000
- Validation Samples: 6,000
- Testing Samples: 10,000

## Architecture

- Two Convolutional Layers
- ReLU Activation
- Max Pooling
- Dropout (0.25 and 0.50)
- Fully Connected Layers
- LogSoftmax

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 98.89% |
| Macro F1-Score | 98.88% |
| Best Epoch | 2 |
| Trainable Parameters | 1,199,882 |
| Correct Predictions | 9,889 |
| Misclassified Images | 111 |

## Analysis and Visualization

- Exploratory Data Analysis
- Learning Curves
- Confusion Matrix
- Classification Report
- Misclassification Analysis
- Confidence-Based Error Analysis
- Feature Maps Visualization

## Notebook

[View MNIST CNN Notebook](mnist-cnn.ipynb)
