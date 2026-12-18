# Vanilla RNN – Movie Review Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-087CAB?logo=kaggle&logoColor=white)
![50,000 reviews](https://img.shields.io/badge/IMDb-50K_reviews-132840)
![Test accuracy 81.96 percent](https://img.shields.io/badge/Test_accuracy-81.96%25-087568)

Can a recurrent network capture the sentiment of an entire review in 64 numbers? This PyTorch model classified **4,098 of 5,000 test reviews correctly**.

![A movie review passes through word embeddings and a 64-unit RNN. The model gives it a positive score of 93.27%.](assets/vanilla-rnn.png)

[Open the notebook](imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb) · [Explore Architecture](docs/architecture.md) · [View results](#results) · [Run on Kaggle](#run-on-kaggle)

## One review, one prediction

The model reads an English movie review one word at a time and predicts whether the overall opinion is positive or negative. The diagram shows a single prediction. The **93.27%** score belongs to that review, while **81.96%** measures accuracy across the test set.

| Review | Positive score | Prediction |
| --- | ---: | --- |
| This movie was amazing and I loved every moment. | 93.27% | Positive |
| The movie was boring and the acting was terrible. | 3.04% | Negative |
| I did not like this movie at all. | 16.35% | Negative |
| The beginning was boring but the ending was amazing. | 43.51% | Negative |

The last review contains both criticism and praise. Its score falls below the 50% decision threshold, so the model returns *Negative*. The binary label leaves out how the viewer felt about each part of the film.

## Dataset and preprocessing

The [IMDb dataset on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) contains 25,000 positive and 25,000 negative reviews. A stratified split keeps both classes equally represented in training (80%), validation (10%) and testing (10%).

1. Lowercase the text, remove HTML and most punctuation, and keep apostrophes in contractions.
2. Split on whitespace. Encode negative as `0` and positive as `1`.
3. Build a vocabulary from **training reviews only**. Reserve two of the 10,000 entries for padding and unknown words.
4. Keep the last 150 tokens of long reviews. Pad shorter ones on the right and record their valid lengths.

## Model architecture

| Stage | PyTorch operation | Role |
| --- | --- | --- |
| Embedding | `nn.Embedding(10000, 100, padding_idx=0)` | Learn a 100-value vector for each word ID. |
| Recurrence | `nn.RNN(100, 64, batch_first=True)` | Update 64 hidden values using the current word and previous state with tanh activation. |
| Readout | `outputs[i, lengths[i] - 1]` | Select the state at the last real word in review i. |
| Classifier | `nn.Linear(64, 1)` | Map that state to one logit per review. |
| Prediction | `torch.sigmoid` | Convert the logit to a positive score. Scores of 0.5 or higher predict positive. |

**Why track lengths?** The example in the diagram has nine words. After padding, it occupies 150 positions. The classifier reads the state at word nine, before the RNN processes the 141 padding positions.

## Training

The model learns through backpropagation through time. `BCEWithLogitsLoss` takes raw logits directly. The training loop clips the gradient norm before each Adam update to limit the effect of exploding gradients.

| Setting | Value |
| --- | --- |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 reviews |
| Epochs | 5 |
| Maximum gradient norm | 1.0 |
| Split seed | 42 |
| Model selection | Lowest validation loss |

![Training and validation loss decline while accuracy rises over five epochs.](assets/training.png)

Validation accuracy rose from **66.46% to 82.24%**. Epoch 5 had the lowest validation loss, so its weights were used for testing.

## Results

| Split | Reviews | Accuracy | Loss |
| --- | ---: | ---: | ---: |
| Training, epoch 5 | 40,000 | 84.00% | 0.3888 |
| Validation | 5,000 | 82.24% | 0.4248 |
| **Test** | **5,000** | **81.96%** | **0.4303** |

The model recognized **86.08% of positive reviews** and **77.84% of negative reviews**. Of its 902 errors, 554 were negative reviews classified as positive and 348 were positive reviews classified as negative.

<p align="center">
  <img src="assets/confusion.png" width="500" alt="Confusion matrix with 1946 true negatives, 554 false positives, 348 false negatives and 2152 true positives">
</p>

## Inference on Custom Reviews

After training, I tested the model on manually written
movie reviews to explore how it handles positive,
negative, negated, and mixed sentiments.

![Model Predictions](assets/custom-predictions.webp)

## Limitations and next experiment

Keeping the last 150 tokens can discard an opinion expressed at the start. Even within that window, a Vanilla RNN can struggle to retain earlier context.

The next experiment will compare this baseline with **LSTM** and **GRU** in separate notebooks. First, check for duplicate reviews across splits. If the split changes, retrain all three models on the same data. Compare accuracy and class recall by review length to see where the models differ.

## Run on Kaggle

1. Import [RNN.ipynb](imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb) into Kaggle and attach the [IMDb dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) as input.
2. Check that `IMDB Dataset.csv` is available under `/kaggle/input`. Enable a GPU for faster training.
3. Run the cells in order. The full training loop starts with fresh weights after the single-batch demonstration.
4. Edit the example reviews and rerun the prediction cell to try your own text.

The final cell saves the model weights, vocabulary and dimensions to `/kaggle/working/sentiment_rnn.pt`. The reported run used PyTorch 2.11.0 with CUDA. Results may vary across runs.

[Back to Deep Learning Projects](../../README.md)
