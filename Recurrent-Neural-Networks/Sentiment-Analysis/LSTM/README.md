# LSTM – Movie Review Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-087CAB?logo=kaggle&logoColor=white)
![IMDb](https://img.shields.io/badge/IMDb-49%2C577_reviews-132840)
![Test accuracy](https://img.shields.io/badge/Test_accuracy-86.71%25-087568)

I trained a PyTorch LSTM to classify English movie reviews as positive or negative. It correctly classified **4,299 of 4,958 test reviews** after I removed duplicate texts before splitting the data.

![Nine words pass through embeddings and an LSTM. The last valid hidden state gives the review a 95.29% positive score.](assets/lstm.png)

[Open the notebook](imdb-movie-review-sentiment-analysis-lstm-pytorch.ipynb) · [Explore architecture](docs/architecture.md) · [Results](#results) · [Run on Kaggle](#run-on-kaggle)

## How the model reads a review

Each word becomes a 100-dimensional vector. The LSTM updates two states as it reads the review. The cell state carries memory forward, and the hidden state provides the representation used for classification.

The example above has nine words. Even though each input has 150 positions, the classifier reads the hidden state at word nine. A linear layer and sigmoid give this review a **95.29% positive score**.

## Checking for duplicate reviews

The original [IMDb dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) contains 50,000 rows. I found 418 duplicate rows by raw text and 423 after cleaning. No cleaned text had conflicting labels.

I kept one copy of each cleaned review and made a stratified split with seed 42. **No identical cleaned text appeared in more than one split.** This check does not rule out paraphrases or identical excerpts after truncation.

| Training | Validation | Test |
| ---: | ---: | ---: |
| 39,661 | 4,958 | 4,958 |

I built the 10,000-entry vocabulary from training reviews only. Long reviews keep their final 150 tokens. Shorter reviews receive padding on the right.

## Training and checkpoint selection

I trained for five epochs with Adam, a learning rate of 0.001, batches of 64 and a gradient norm limit of 1.0. The loss function was `BCEWithLogitsLoss`.

![Training loss continued to fall after validation loss reached its minimum at epoch three.](assets/training.png)

Validation loss reached its minimum at **epoch 3**. Over the next two epochs, training accuracy rose to 92.00% while validation accuracy fell to 84.31%. I restored the epoch 3 weights for testing.

## Results

| Split | Accuracy | Loss |
| --- | ---: | ---: |
| Training during epoch 3 | 87.47% | 0.3090 |
| Validation at epoch 3 | 86.14% | 0.3308 |
| **Test** | **86.71%** | **0.3316** |

The model correctly identified 2,175 negative and 2,124 positive reviews. It missed 364 positive reviews and 295 negative reviews. Macro F1 was **0.87**.

<p align="center">
  <img src="assets/confusion.png" width="480" alt="Confusion matrix showing 2175 true negatives, 295 false positives, 364 false negatives and 2124 true positives">
</p>

## Inference on custom reviews

I tried five hand-written reviews after training. The model predicts positive at a score of 50% or higher.

| Review | Positive score | Prediction |
| --- | ---: | --- |
| This movie was amazing and I loved every moment. | 95.29% | Positive |
| The movie was boring and the acting was terrible. | 0.79% | Negative |
| I did not like this movie at all. | 37.73% | Negative |
| The story was beautiful and the actors were excellent. | 88.79% | Positive |
| The beginning was boring but the ending was amazing. | 74.38% | Positive |

The last example shows a limitation of assigning one label to an entire review. The model predicts positive overall, even though the reviewer disliked the beginning.

## Comparing experiments

The [Vanilla RNN](../Vanilla-RNN/) and LSTM now use the same cleaned reviews, stratified split, training vocabulary and 150-token limit. Both runs selected the checkpoint with the lowest validation loss.

| Model | Test accuracy | False positives | False negatives | Total errors |
| --- | ---: | ---: | ---: | ---: |
| Vanilla RNN | 79.71% | 541 | 465 | 1,006 |
| LSTM | 86.71% | 295 | 364 | 659 |

The LSTM made **347 fewer errors** on these 4,958 reviews. Most of the difference came from fewer negative reviews classified as positive (246 fewer). These results describe one run per model.

## Run on Kaggle

1. Import the [notebook](imdb-movie-review-sentiment-analysis-lstm-pytorch.ipynb) into Kaggle and attach the [IMDb CSV](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
2. Enable a GPU for faster training and run the cells in order. The recorded run used PyTorch 2.11.0 with CUDA.
3. Edit the custom reviews to try new examples. The final cell saves the selected weights, vocabulary and dimensions to `/kaggle/working/sentiment_lstm.pt`.

[Compare Vanilla RNN, LSTM and GRU](../README.md) · [Back to Deep Learning Projects](../../README.md)
