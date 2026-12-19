# IMDb sentiment analysis · Vanilla RNN, LSTM and GRU

How much does the recurrent layer change sentiment classification when the reviews, vocabulary and training settings stay the same?

**The GRU had the highest test accuracy (87.21%) and the lowest test loss (0.3053).** It classified 25 more reviews correctly than the LSTM out of 4,958. The LSTM was better at recognizing negative reviews. That difference matters if a missed complaint costs more than a missed compliment.

[Vanilla RNN](Vanilla-RNN/) · [LSTM](LSTM/) · [GRU](GRU/) · [Experimental setup](#experimental-setup) · [Five custom reviews](#five-custom-reviews)

## Comparative analysis

| Model | Selected epoch | Correct | Test accuracy | Test loss | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Vanilla RNN](Vanilla-RNN/imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb) | 5 | 3,952 | 79.71% | 0.4623 | 0.7970 |
| [LSTM](LSTM/imdb-movie-review-sentiment-analysis-lstm-pytorch.ipynb) | 3 | 4,299 | 86.71% | 0.3316 | 0.8671 |
| [GRU](GRU/imdb-movie-review-sentiment-analysis-gru-pytorch.ipynb) | 3 | **4,324** | **87.21%** | **0.3053** | **0.8717** |

All metrics refer to the selected checkpoints on the same test set. I calculated macro F1 by averaging the two class F1 scores from each confusion matrix. Both gated models round to 0.87 in the notebooks' two-decimal reports.

![The Vanilla RNN made 1,006 errors, the LSTM 659 and the GRU 634. The LSTM had the fewest false positives and the GRU the fewest false negatives.](assets/test-errors.png)

### What accounts for the 25-review difference?

The test set contains 2,470 negative and 2,488 positive reviews. A false positive is a negative review classified as positive. A false negative is a positive review classified as negative.

| Confusion matrix | False positives | False negatives | Negative recall | Positive recall |
| --- | ---: | ---: | ---: | ---: |
| [Vanilla RNN](Vanilla-RNN/assets/confusion.png) | 541 | 465 | 78.10% | 81.31% |
| [LSTM](LSTM/assets/confusion.png) | **295** | 364 | **88.06%** | 85.37% |
| [GRU](GRU/assets/confusion.png) | 453 | **181** | 81.66% | **92.73%** |

At the shared 0.5 threshold, the GRU missed **183 fewer positive reviews** than the LSTM but misclassified **158 more negative reviews**. That leaves 25 fewer errors overall, a difference of **0.50 percentage points**. Compared with the Vanilla RNN, the GRU made 372 fewer errors and the LSTM made 347 fewer.

If the goal is to flag negative feedback for a support team, the LSTM missed the fewest complaints in this experiment. If both types of mistakes cost the same, the GRU made the fewest mistakes. A different decision threshold could change those rankings. I would tune it on validation data before evaluating it on a fresh test set.

## Checkpoint selection

Each run lasted five epochs. After every epoch, I measured validation loss and saved the best weights so far. I restored those weights before testing.

![Validation loss and accuracy for all five epochs. Circles mark the lowest validation loss for the Vanilla RNN at epoch 5 and for the LSTM and GRU at epoch 3.](assets/validation.png)

| Model | Lowest validation loss | Accuracy at that epoch | Highest validation accuracy |
| --- | ---: | ---: | ---: |
| Vanilla RNN | 0.4486 · epoch 5 | 80.44% | 80.82% · epoch 4 |
| LSTM | 0.3308 · epoch 3 | 86.14% | 86.14% · epoch 3 |
| GRU | 0.3087 · epoch 3 | 86.69% | 87.58% · epoch 4 |

- **Vanilla RNN** continued to improve on validation loss through epoch 5, even as accuracy dipped slightly.
- **LSTM** training loss fell from 0.3090 to 0.2140 between epochs 3 and 5 while validation loss rose from 0.3308 to 0.3839. This divergence is consistent with overfitting.
- **GRU** gained 0.89 percentage points of validation accuracy in epoch 4 while loss rose by 0.0003. The checkpoint rule kept epoch 3. By epoch 5, training loss had dropped to 0.1608 and validation loss had risen to 0.3594.

[Vanilla RNN training curves](Vanilla-RNN/assets/training.png) · [LSTM training curves](LSTM/assets/training.png) · [GRU training curves](GRU/assets/training.png)

## What changes inside the model?

| Architecture | State carried between words | Recurrent parameters | Total parameters |
| --- | --- | ---: | ---: |
| [Vanilla RNN](Vanilla-RNN/docs/architecture.md) | One hidden state updated with tanh | 10,624 | 1,010,689 |
| [LSTM](LSTM/docs/architecture.md) | Hidden and cell states with input, forget and output gates | 42,496 | 1,042,561 |
| [GRU](GRU/docs/architecture.md) | One hidden state with reset and update gates | 31,872 | 1,031,937 |

The GRU uses **25% fewer recurrent parameters** than the LSTM. The embedding accounts for one million parameters in each model, so the reduction across the full network is about **1.02%**. The notebooks did not benchmark runtime or peak memory. Parameter counts alone cannot establish a speed advantage.

## Experimental setup

I used the same [IMDb 50K CSV](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) in all three notebooks.

| Setting | Shared across the three runs |
| --- | --- |
| Cleaning | Lowercase, remove HTML, keep English letters and apostrophes, normalize whitespace |
| Deduplication | Remove 423 extra rows after cleaning, leaving 49,577 unique cleaned texts |
| Stratified split | 39,661 training · 4,958 validation · 4,958 test · seed 42 |
| Vocabulary | Training data only · 10,000 entries including padding and unknown tokens |
| Input | Final 150 tokens, right padding, last valid hidden state |
| Network | 100-dimensional embeddings · one unidirectional recurrent layer · 64 hidden units · one logit |
| Training | PyTorch 2.11.0 with CUDA · seed 42 · Adam at 0.001 · batch size 64 · gradient norm limit 1.0 |
| Evaluation | Lowest validation `BCEWithLogitsLoss` · positive when the logit is at least zero |

### Split verification

I replayed the three preprocessing pipelines on the same CSV and compared the ordered texts, labels, valid lengths, token IDs and vocabulary mappings. They matched across models. No identical cleaned text or encoded sequence crossed a split boundary. Truncation and unknown-word substitution produced nine repeated encoded rows within training and one within validation. None occurred within the test set. These checks cannot rule out paraphrases.

The [earlier RNN split](Vanilla-RNN/README.md#why-the-split-changed) shared 69 cleaned texts between training and test. This comparison uses the retrained RNN on the deduplicated split.

## Five custom reviews

Each percentage is the positive score for a hand-written review. All three models assigned the same binary labels at 50%, even when their scores differed.

| Review | Vanilla RNN | LSTM | GRU |
| --- | ---: | ---: | ---: |
| This movie was amazing and I loved every moment. | 84.75% | 95.29% | 95.51% |
| The movie was boring and the acting was terrible. | 6.81% | 0.79% | 1.24% |
| I did not like this movie at all. | 25.97% | 37.73% | 27.16% |
| The story was beautiful and the actors were excellent. | 89.70% | 88.79% | 90.73% |
| The beginning was boring but the ending was amazing. | 63.34% | 74.38% | 65.61% |

The last review contains both praise and criticism. Each model returned a single positive label, which loses the distinction between the beginning and ending. Five examples illustrate model behavior but cannot establish how well each model handles negation or mixed sentiment in general.

## How much can we conclude?

Both gated networks outperformed the Vanilla RNN on this split. The GRU's small lead over the LSTM comes from one run per architecture. The saved confusion matrices show error totals but do not identify which reviews the models disagreed on. They cannot establish statistical significance for the paired comparison.

A follow-up experiment would repeat training with several seeds, save predictions by review ID, and compare the models on the same examples. Grouping reviews by their original length would also help test whether either gated model performs better on longer texts. All three models discard words before the last 150 tokens.

[Back to Deep Learning Projects](../README.md)
