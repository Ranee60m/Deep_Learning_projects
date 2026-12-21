# MNIST Handwritten Digit Classification

A comparative study of CNN architectures for handwritten
digit recognition using PyTorch.

## Dataset

- Dataset: MNIST
- Classes: 10 (0–9)
- Image Size: 28 × 28 Grayscale
- Training Samples: 54,000
- Validation Samples: 6,000
- Testing Samples: 10,000

## Model Comparison

| Model | Test Accuracy | Macro F1 | Parameters |
|-------|---------------|----------|------------|
| [Basic CNN](Basic-CNN/) | 98.89% | 98.88% | 1,199,882 |
| LeNet-5 | — | — | — |
| Lightweight CNN | — | — | — |

## Research Objectives

- Compare different CNN architectures.
- Investigate model complexity and efficiency.
- Analyze classification errors.
- Visualize intermediate feature representations.
- Evaluate the relationship between model size and accuracy.

## Baseline Findings

The Basic CNN correctly classified 9,889 out of 10,000
test images.

- Digit 7 achieved the highest recall.
- Digit 9 achieved the lowest recall.
- Digits 4 and 9 were the most frequently confused pair.
- 25 incorrect predictions had high confidence scores.
