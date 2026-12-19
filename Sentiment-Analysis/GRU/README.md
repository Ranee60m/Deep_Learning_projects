# GRU – Movie Review Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
[![Open on Kaggle](https://img.shields.io/badge/Kaggle-087CAB?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/raneemababneh/imdb-movie-review-sentiment-analysis-gru-pytorch)
![49,577 unique cleaned reviews](https://img.shields.io/badge/IMDb-49%2C577_reviews-132840)
![Test accuracy 87.21 percent](https://img.shields.io/badge/Test_accuracy-87.21%25-087568)

Can a gated recurrent unit (GRU) match an LSTM with fewer recurrent parameters? My GRU classified **4,324 of 4,958 test reviews correctly (87.21%)**. It made 25 fewer errors than the LSTM in these runs, although the LSTM recognized more negative reviews.

![The nine words of “This movie was amazing and I loved every moment.” pass through embeddings and a GRU. The model gives the review a 95.51% positive score.](assets/gru.png)

[Open on Kaggle](https://www.kaggle.com/code/raneemababneh/imdb-movie-review-sentiment-analysis-gru-pytorch) · [View the notebook](imdb-movie-review-sentiment-analysis-gru-pytorch.ipynb) · [Explore the architecture](docs/architecture.md) · [Results](#results) · [Compare all three models](../README.md)

## How the GRU reads a review

Each word becomes a 100-dimensional vector. The **reset gate** controls how much of the previous state's transformed information contributes to a candidate. The **update gate** mixes that candidate with the previous hidden state. The GRU carries a single 64-dimensional state between words.

In the example above, the classifier reads the hidden state at “moment”, the ninth word. It skips the remaining 141 padding positions when selecting the state. A linear layer and sigmoid give this review a **95.51% positive score**.

The notebook also computes one step by hand and checks all 64 values against PyTorch. [See the equations and parameter counts](docs/architecture.md).

## Data and split checks

The [IMDb dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) contains 50,000 reviews. I found 418 extra rows by raw text and 423 after lowercasing, removing HTML and normalizing punctuation and whitespace. No cleaned review had conflicting labels. I kept the first copy of each cleaned review before making a stratified split with seed 42.

| Training | Validation | Test |
| ---: | ---: | ---: |
| 39,661 | 4,958 | 4,958 |

The notebook checks that no identical cleaned text crosses split boundaries. I built the 10,000-entry vocabulary from training reviews only. Long reviews keep the final 150 tokens. Shorter reviews receive right padding.

## Training and checkpoint selection

I trained for five epochs with `BCEWithLogitsLoss`, Adam at 0.001, batches of 64 and a gradient norm limit of 1.0. I saved the weights with the lowest validation loss.

![Training loss decreases throughout. Validation loss reaches 0.3087 at epoch three and rises to 0.3594 by epoch five.](assets/training.png)

**Why epoch 3?** Validation accuracy rose from 86.69% to 87.58% in epoch 4, but validation loss also rose slightly, from 0.3087 to 0.3090. Accuracy counts correct decisions at one threshold. Loss also accounts for the scores behind those decisions. The selection rule kept epoch 3.

## Results

| Split | Accuracy | Loss |
| --- | ---: | ---: |
| Training during epoch 3 | 89.69% | 0.2578 |
| Validation at epoch 3 | 86.69% | 0.3087 |
| **Test** | **87.21%** | **0.3053** |

The model recognized **2,307 of 2,488 positive reviews (92.73%)** and **2,017 of 2,470 negative reviews (81.66%)**. Of its 634 mistakes, 453 were negative reviews classified as positive and 181 were positive reviews classified as negative.

<p align="center">
  <img src="assets/confusion.png" width="480" alt="GRU confusion matrix with 2,017 true negatives, 453 false positives, 181 false negatives and 2,307 true positives">
</p>

## Inference on custom reviews

I tried the same five hand-written reviews with each model. A sigmoid score of at least 50% gives a positive label.

![Five GRU positive scores in order, 95.51%, 1.24%, 27.16%, 90.73% and 65.61%.](assets/custom-predictions.png)

The GRU scored “I did not like this movie at all.” at 27.16% positive. It scored the mixed review about a boring beginning and an amazing ending at 65.61%. These examples illustrate individual decisions. The [comparison](../README.md#five-custom-reviews) shows all three models' scores side by side.

## Run on Kaggle

1. Open the [Kaggle notebook](https://www.kaggle.com/code/raneemababneh/imdb-movie-review-sentiment-analysis-gru-pytorch) and choose **Copy & Edit**, or import the [GitHub copy](imdb-movie-review-sentiment-analysis-gru-pytorch.ipynb).
2. Check that the [IMDb CSV](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) is attached. To reproduce the experiment, run the cells in order. The recorded run used PyTorch 2.11.0 with CUDA.
3. Look in `/kaggle/working/` for `training.png`, `confusion.png` and `sentiment_gru.pt`. The checkpoint contains the selected weights, vocabulary, embedding and hidden dimensions, and maximum input length.

[Compare Vanilla RNN, LSTM and GRU](../README.md) · [Back to Deep Learning Projects](../../README.md)
