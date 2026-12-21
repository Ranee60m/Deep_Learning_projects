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

## Animal face classification · AFHQ

I trained a [custom CNN](Convolutional-Neural-Networks/Animal-Face-Classification/Custom-CNN/) from scratch to classify 64 × 64 RGB images as cat, dog or wild. With two convolutional layers, it classified **717 of 750** held-out images correctly (**95.60% accuracy**, **0.956 macro F1**).

[View the animal face classification experiments](Convolutional-Neural-Networks/Animal-Face-Classification/)

## Handwritten Digit Recognition · MNIST

I trained a [Basic CNN](Convolutional-Neural-Networks/MNIST-Classification/Basic-CNN/)
using PyTorch to classify handwritten digits from 0 to 9.

The model achieved **98.89% test accuracy**, correctly
classifying **9,889 out of 10,000** test images.

The experiment includes feature map visualization,
learning curves, confusion matrix analysis and
confidence-based error analysis.

[Explore MNIST classification experiments](Convolutional-Neural-Networks/MNIST-Classification/)

## IMDb sentiment analysis

I trained three recurrent networks to classify English movie reviews. After removing 423 duplicate rows, I used the same 39,661 training, 4,958 validation and 4,958 test reviews for every experiment.

| Model | Selected epoch | Correct on the same test set | Test accuracy | Test loss |
| --- | ---: | ---: | ---: | ---: |
| [Vanilla RNN](Recurrent-Neural-Networks/Sentiment-Analysis/Vanilla-RNN/) | 5 | 3,952 / 4,958 | 79.71% | 0.4623 |
| [LSTM](Recurrent-Neural-Networks/Sentiment-Analysis/LSTM/) | 3 | 4,299 / 4,958 | 86.71% | 0.3316 |
| [GRU](Recurrent-Neural-Networks/Sentiment-Analysis/GRU/) | 3 | **4,324 / 4,958** | **87.21%** | **0.3053** |

The GRU made **25 fewer errors** than the LSTM overall. The LSTM identified **158 more negative reviews** correctly. [Compare the three models, their learning curves and their errors](Recurrent-Neural-Networks/Sentiment-Analysis/README.md).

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

