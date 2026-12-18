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

## IMDb sentiment analysis

I trained two recurrent networks on the same 39,661 movie reviews and selected their checkpoints using 4,958 validation reviews. Both experiments use a vocabulary built from training reviews only. Removing 423 duplicate rows before splitting left 49,577 distinct cleaned reviews.

| Model | Selected epoch | Correct on the same test set | Test accuracy | Test loss |
| --- | ---: | ---: | ---: | ---: |
| [Vanilla RNN](Sentiment-Analysis/Vanilla-RNN/) | 5 | 3,952 / 4,958 | 79.71% | 0.4623 |
| [LSTM](Sentiment-Analysis/LSTM/) | 3 | 4,299 / 4,958 | 86.71% | 0.3316 |

The LSTM made **347 fewer errors** in these runs. [See how the reviews were split and checked for overlap](Sentiment-Analysis/Vanilla-RNN/README.md#why-the-split-changed).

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
