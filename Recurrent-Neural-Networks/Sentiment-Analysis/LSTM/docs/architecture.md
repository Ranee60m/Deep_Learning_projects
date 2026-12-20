# Inside SentimentLSTM

[Project overview](../README.md) · [Notebook](../imdb-movie-review-sentiment-analysis-lstm-pytorch.ipynb)

## From token IDs to one score

B is the batch size. Each review occupies 150 positions. The model tracks its valid length before padding.

```mermaid
flowchart TD
    X["Token IDs · B × 150"] --> E["Embedding · 100 values per word"]
    E --> R["LSTM · 64 hidden units"]
    R -->|"B × 150 × 64"| S["Select last valid hidden state"]
    L["Review lengths"] --> S
    S -->|"B × 64"| F["Linear · 64 to 1"]
    F --> Z["One logit per review"]
    Z -->|Training| B["BCEWithLogitsLoss"]
    Y["Labels"] --> B
    Z -->|Inference| P["Sigmoid"]
    P --> D{"Score ≥ 0.5?"}
    D -->|Yes| A["Positive"]
    D -->|No| N["Negative"]
```

| Module | Configuration | Parameters |
| --- | --- | ---: |
| Embedding | 10,000 entries × 100 values, padding index 0 | 1,000,000 |
| LSTM | One unidirectional layer, 100 inputs, 64 hidden units | 42,496 |
| Linear | 64 weights and one bias | 65 |
| **Total** | Includes the fixed padding row | **1,042,561** |

## Inside one time step

PyTorch's standard LSTM has no peephole connections. The current word vector and previous hidden state feed all four blocks. The previous cell state contributes directly to the memory update.

```mermaid
flowchart TD
    X["Current word and previous hidden state"] --> I["Input gate · sigmoid"]
    X --> F["Forget gate · sigmoid"]
    X --> Z["Candidate · tanh"]
    X --> O["Output gate · sigmoid"]
    F --> K["Keep old memory"]
    C["Previous cell state"] --> K
    I --> A["Write new content"]
    Z --> A
    K --> M["Add to form new cell state"]
    A --> M
    M --> T["tanh"]
    T --> H["Multiply to form new hidden state"]
    O --> H
```

The notebook computes the four blocks manually in PyTorch order. It splits 256 values into four vectors of length 64. Each vector uses its own input weights, recurrent weights and biases.

```python
ai, af, az, ao = gates.chunk(4, dim=1)
i, f, z, o = ai.sigmoid(), af.sigmoid(), az.tanh(), ao.sigmoid()
c = f * c0 + i * z
h = o * c.tanh()
```

The notebook checks both states against `nn.LSTM` with `torch.testing.assert_close` before training. Both checks passed. This verifies the equations for the example step.

## Why select the last valid position?

Padding gives every input the same length. The recurrent state can still change when processing a zero vector. The classifier uses `outputs[rows, lengths - 1]` so each review contributes its final real word's state. For a nine-word review, that is index 8.
