<h1 align="center">Deep Learning Projects</h1>

<p align="center">
  <b>Computer Vision • Natural Language Processing • PyTorch</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white">
</p>

---

## About This Repository

This repository documents my learning journey in Deep Learning
through practical implementations, experiments, and model evaluation.

Each project connects theoretical concepts with real-world
applications, covering data preprocessing, neural network
architectures, training, evaluation, and error analysis.

## Projects Overview

| # | Project | Domain | Architecture | Status |
|---|---------|--------|--------------|--------|
| 01 | Animal Image Classification | Computer Vision | CNN | ✅ Completed |
| 02 | Movie Review Sentiment Analysis | NLP | Vanilla RNN | ✅ Completed |
| 03 | Sentiment Analysis | NLP | LSTM | Planned |
| 04 | Sentiment Analysis | NLP | GRU | Planned |

---

## 01. Animal Image Classification

> Can a neural network recognize an animal from an image?

A computer vision project exploring how Convolutional Neural
Networks learn visual features and classify animal images.

### How It Works

```mermaid
flowchart LR
    A[Animal Image] --> B[Convolution]
    B --> C[Feature Extraction]
    C --> D[Classification]
    D --> E[Predicted Animal]

    style A fill:#dbeafe,color:#172554
    style B fill:#ede9fe,color:#4c1d95
    style C fill:#ede9fe,color:#4c1d95
    style D fill:#fef3c7,color:#78350f
    style E fill:#dcfce7,color:#14532d
```

**Key Concepts**

- Image preprocessing
- Convolutional Neural Networks
- Feature extraction
- Image classification

---

## 02. Movie Review Sentiment Analysis

> Can a neural network understand the sentiment behind a movie review?

A Natural Language Processing project using a Vanilla RNN
to classify IMDB movie reviews as positive or negative.

### How It Works

```mermaid
flowchart LR
    A[Movie Review] --> B[Tokenization]
    B --> C[Word Embeddings]
    C --> D[Vanilla RNN]
    D --> E[Linear Layer]
    E --> F[Sigmoid]
    F --> G[Positive]
    F --> H[Negative]

    style A fill:#dbeafe,color:#172554
    style C fill:#ede9fe,color:#4c1d95
    style D fill:#ede9fe,color:#4c1d95
    style G fill:#dcfce7,color:#14532d
    style H fill:#fee2e2,color:#7f1d1d
```

### Sample Predictions

| Review | Prediction | Positive Score |
|--------|------------|----------------|
| This movie was amazing and I loved every moment. | 🟢 Positive | 93.27% |
| The movie was boring and the acting was terrible. | 🔴 Negative | 3.04% |
| I did not like this movie at all. | 🔴 Negative | 16.35% |

### Performance

| Metric | Result |
|--------|--------|
| Dataset Size | 50,000 reviews |
| Training Accuracy | 84.00% |
| Validation Accuracy | 82.24% |
| Test Accuracy | 81.96% |
| Test Loss | 0.4303 |
| Macro F1-Score | 0.82 |

**Key Concepts**

- Text preprocessing and tokenization
- Word embeddings
- Recurrent Neural Networks
- Backpropagation Through Time (BPTT)
- Gradient clipping
- Binary classification

---

## Model Comparison

The following experiments explore how different recurrent
architectures perform on the same sentiment classification task.

| Architecture | Test Accuracy | Macro F1 | Status |
|--------------|---------------|----------|--------|
| Vanilla RNN | 81.96% | 0.82 | Completed |
| LSTM | — | — | Planned |
| GRU | — | — | Planned |

---

## Learning Roadmap

- [x] Convolutional Neural Networks (CNN)
- [x] Recurrent Neural Networks (RNN)
- [ ] Long Short-Term Memory (LSTM)
- [ ] Gated Recurrent Unit (GRU)
- [ ] Bidirectional Recurrent Networks
- [ ] Comparative Model Evaluation

---

## Development Environment

- **Language:** Python
- **Framework:** PyTorch
- **Environment:** Kaggle Notebooks
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Evaluation:** Scikit-learn

---

<p align="center">
  Developed by <a href="https://github.com/Ranee60m">Ranee60m</a>
</p>
