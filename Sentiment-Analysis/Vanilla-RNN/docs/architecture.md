# Inside SentimentRNN

[Project overview](../README.md) · [PyTorch notebook](../imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb)

How does a batch of 64 movie reviews become 64 predictions? `SentimentRNN` reads up to 150 tokens per review and returns one raw score (logit) for each review.

## Before the forward pass

The notebook removes duplicate cleaned reviews before the [stratified split](../README.md#why-the-split-changed). It uses only the 39,661 training reviews to assign word IDs. Each example contains the last 150 token IDs, with padding on the right if needed, and a valid length. The notebook checks for shared cleaned texts and shared ID sequences across splits.

The network itself is unchanged. For a batch size of 64, one training epoch has 619 full batches and a final batch of 45 reviews. The diagram shows a full batch.

## From token IDs to logits

```mermaid
flowchart TD
    X["Token IDs · 64 × 150"] --> E
    L["Valid lengths · 64"] --> S
    subgraph M["SentimentRNN.forward(x, lengths)"]
        E["self.embedding · nn.Embedding"] -->|"64 × 150 × 100"| R["self.rnn · nn.RNN · tanh"]
        R -->|"64 × 150 × 64"| S["Select the last valid state"]
        S -->|"64 × 64"| F["self.fc · nn.Linear"]
        F -->|"64 × 1"| Q["squeeze(1)"]
    end
    Q --> Z["64 logits"]
    Z -->|Training| B["BCEWithLogitsLoss"]
    Y["64 labels"] --> B
    Z -->|Prediction| P["Sigmoid"]
    P --> D{"Score ≥ 0.5?"}
    D -->|Yes| A["Positive"]
    D -->|No| N["Negative"]
    classDef layer fill:#103151,stroke:#79b7eb,color:#fff
    classDef readout fill:#075e54,stroke:#70dcc3,color:#fff
    class E,R,F layer
    class S,A readout
```

[Open the diagram as a PNG](../assets/mermaid-diagram.png)

## The three layers in `__init__()`

The constructor registers three PyTorch modules. Each call to `forward()` reuses those modules. The batch size of 64 in the diagram is an example. The model also accepts a single review.

| Module | Configuration | What it learns | Parameters |
| --- | --- | --- | ---: |
| `self.embedding` | `nn.Embedding(10000, 100, padding_idx=0)` | A 100-value vector per vocabulary entry. Row 0 stays fixed for padding. | 1,000,000 |
| `self.rnn` | `nn.RNN(100, 64, batch_first=True, nonlinearity="tanh")` | How to combine each word vector with the previous 64-value state. | 10,624 |
| `self.fc` | `nn.Linear(64, 1)` | How to turn a review's selected state into one logit. | 65 |
| **Total** | | **Includes the padding row** | **1,010,689** |

The RNN uses the same weights at every word. Its 10,624 parameters come from the input weights (64 × 100), recurrent weights (64 × 64) and two bias vectors (64 each).

## Why forward() needs lengths

Consider **“I did not like this movie at all.”** The review contains eight tokens. Its padded input has 150 positions, so the last real token, `all`, is at index 7.

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | **7** | 8–149 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Token | I | did | not | like | this | movie | at | **all** | PAD |

`nn.RNN` returns both `outputs` (one state per position) and `hidden` (the state after the final processed position). Even a zero embedding can change the recurrent state. Selecting `outputs[i, lengths[i] - 1]` gives each review its state at the last real word.

The linear layer produces a tensor of shape `[batch, 1]`. Calling `squeeze(1)` removes only the last dimension, keeping the batch dimension even for one review.

## Training and prediction

- **Training** uses the raw logits with `BCEWithLogitsLoss`. The loss handles sigmoid internally. Gradients flow back through time, then the training loop clips their norm to 1.0 before the Adam update.
- **Prediction** applies `torch.sigmoid` outside the class. The checkpoint with the lowest validation loss came from epoch 5. With these weights, the example above scored **25.97%** positive, so the prediction was **Negative**.

<details>
<summary>View the complete SentimentRNN class from the notebook</summary>

```python
class SentimentRNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            nonlinearity="tanh"
        )

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        outputs, hidden = self.rnn(embedded)

        lengths = lengths.to(x.device)

        last_hidden = outputs[
            torch.arange(x.size(0), device=x.device),
            lengths - 1
        ]

        logits = self.fc(last_hidden)

        return logits.squeeze(1)
```

</details>
