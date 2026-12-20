# Vanilla RNN – Movie Review Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-087CAB?logo=kaggle&logoColor=white)
![49,577 unique cleaned reviews](https://img.shields.io/badge/IMDb-49%2C577_reviews-132840)
![Test accuracy 79.71 percent](https://img.shields.io/badge/Test_accuracy-79.71%25-087568)

Can a recurrent network capture the sentiment of an entire movie review in 64 numbers? This PyTorch model correctly classified **3,952 of 4,958 test reviews (79.71%)** after I removed duplicate reviews before splitting the data.

![The RNN reads nine tokens and assigns one example a positive score of 84.75%.](assets/vanilla-rnn.png)

[Open on Kaggle](https://www.kaggle.com/code/raneemababneh/imdb-movie-review-sentiment-analysis-rnn-pytorch) · [View the notebook](imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb) · [Explore the architecture](docs/architecture.md) · [View results](#results) · [Run on Kaggle](#run-on-kaggle)

## Why the split changed

The [IMDb dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) starts with 25,000 positive and 25,000 negative reviews. Recreating the [original split](https://github.com/Ranee60m/Deep_Learning_projects/blob/d180c7b5adb679408d8e768b415ef8a9f3032d06/Sentiment-Analysis/Vanilla-RNN/imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb) revealed **69 cleaned reviews shared by training and test**. Seeing the same text during training can make an evaluation overly optimistic.

I lowercased the text, removed HTML and punctuation except apostrophes, and normalized whitespace. There were **418** extra rows by raw text and **423** by cleaned text. No cleaned review had conflicting labels. I kept one copy per cleaned review, then made a stratified 80/10/10 split with seed 42.

| Split | Negative | Positive | Total |
| --- | ---: | ---: | ---: |
| Training | 19,757 | 19,904 | 39,661 |
| Validation | 2,469 | 2,489 | 4,958 |
| Test | 2,470 | 2,488 | 4,958 |
| **Total** | **24,696** | **24,881** | **49,577** |

The notebook checks all three pairs of splits twice. **Zero full cleaned reviews and zero encoded sequences crossed split boundaries.** The second check matters because different reviews can end with the same 150 tokens or contain words mapped to the same unknown token. These checks cannot detect paraphrases.

## How the model reads a review

1. Split each review on whitespace. Build the 10,000-entry vocabulary from training reviews only, including `<PAD>` and `<UNK>`.
2. Keep the last 150 tokens. Pad shorter reviews on the right and record their lengths.
3. Map each word ID to a 100-dimensional embedding. Use a single tanh RNN layer to update 64 hidden values per token.
4. Select the hidden state at the last real token. A linear layer maps it to one logit. At inference, a sigmoid score of 0.5 or higher predicts positive.

In the diagram, the model uses the state at **“moment”**, the ninth word. The remaining 141 positions contain padding. [See the tensor shapes and parameter counts](docs/architecture.md).

## Training

I trained for five epochs with Adam, a learning rate of 0.001, batches of 64 and `BCEWithLogitsLoss`. The training loop clips the gradient norm to 1.0 before each update.

![Training and validation loss fall over five epochs. Validation accuracy peaks at epoch four.](assets/training.png)

Validation accuracy peaked at **80.82% in epoch 4**. Validation loss continued to fall from 0.4517 to **0.4486 in epoch 5**. I selected the checkpoint with the lowest validation loss, so the results below use epoch 5.

## Results

| Split | Accuracy | Loss |
| --- | ---: | ---: |
| Training during epoch 5 | 83.98% | 0.3883 |
| Validation at epoch 5 | 80.44% | 0.4486 |
| **Test** | **79.71%** | **0.4623** |

The model recognized **78.10% of negative reviews** and **81.31% of positive reviews**. It made 1,006 errors, predicting positive for 541 negative reviews and negative for 465 positive reviews.

<p align="center">
  <img src="assets/confusion.png" width="480" alt="Test confusion matrix with 1,929 true negatives, 541 false positives, 465 false negatives and 2,023 true positives">
</p>

The [LSTM](../LSTM/) scored **86.71%** on the same 4,958 test reviews. It made 347 fewer errors, a difference of **7.00 percentage points** in accuracy. The earlier RNN used a different test set, so the change in its score cannot be attributed to deduplication alone.

## Inference on custom reviews

The model gave “This movie was amazing and I loved every moment.” an **84.75% positive score**. That number describes one review. Test accuracy measures how often predictions match labels across the whole test set.

![Positive scores for five custom reviews, with a dashed line at the 50% decision threshold.](assets/custom-predictions.webp)

<details>
<summary>Read the five examples as a table</summary>

| Review | Positive score | Prediction |
| --- | ---: | --- |
| This movie was amazing and I loved every moment. | 84.75% | Positive |
| The movie was boring and the acting was terrible. | 6.81% | Negative |
| I did not like this movie at all. | 25.97% | Negative |
| The story was beautiful and the actors were excellent. | 89.70% | Positive |
| The beginning was boring but the ending was amazing. | 63.34% | Positive |

</details>

The last review criticizes the beginning and praises the ending. A single positive label hides that distinction. For longer reviews, keeping only the last 150 tokens can also discard the opening opinion.

## Run on Kaggle

1. Import the [notebook](imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb) and attach the [IMDb dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) with **Add Input**. Keep a single copy of `IMDB Dataset.csv` under `/kaggle/input`.
2. Run the cells in order. The full training loop starts with fresh weights after the single-batch demonstration. The recorded run used PyTorch 2.11.0 with CUDA. Results can vary by device.
3. Edit the five examples to try your own reviews. The final code cell saves the selected weights, vocabulary and dimensions to `/kaggle/working/sentiment_rnn.pt`.

### Refresh the figures after a new run

Save the executed notebook with its outputs under the existing filename. Keep the five short example sentences and their printed format for the two prediction graphics. From this directory, run the following command with Matplotlib and a WebP-enabled Pillow installation.

```bash
python export_figures.py
```

The [exporter](export_figures.py) copies the training curves and confusion matrix and draws both example graphics from the saved predictions. It reads the notebook without running it. Update the written results and badges separately if the numbers change.

[Compare Vanilla RNN, LSTM and GRU](../README.md) · [Back to Deep Learning Projects](../../README.md)
