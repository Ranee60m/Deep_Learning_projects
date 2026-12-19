# Inside SentimentGRU

[Project overview](../README.md) · [PyTorch notebook](../imdb-movie-review-sentiment-analysis-gru-pytorch.ipynb) · [Compare the models](../../README.md)

## From word IDs to a prediction

`B` is the number of reviews in a batch. A full batch contains 64 reviews. Each row holds 150 token IDs and has a separate valid length.

```mermaid
flowchart TD
    X["Token IDs · B × 150"] --> E["Embedding · 100 values per token"]
    E -->|"B × 150 × 100"| G["GRU · 64 hidden units"]
    G -->|"B × 150 × 64"| S["Select the last valid hidden state"]
    L["Valid lengths · B"] --> S
    S -->|"B × 64"| F["Linear · 64 to 1"]
    F -->|"B × 1"| Z["squeeze(1) · B logits"]
    Z -->|Training| C["BCEWithLogitsLoss"]
    Y["Binary labels · B"] --> C
    Z -->|Inference| P["Sigmoid"]
    P --> D{"Score ≥ 0.5?"}
    D -->|Yes| A["Positive"]
    D -->|No| N["Negative"]
```

The model processes the padded sequence. Even a zero embedding can change the recurrent state, so the classifier selects the output at each review's last real word.

```python
rows = torch.arange(x.size(0), device=x.device)
last_hidden = outputs[rows, lengths.to(x.device) - 1]
return self.fc(last_hidden).squeeze(1)
```

For a nine-word review this selects index 8. Taking `h_n` would include another 141 steps. The final `squeeze(1)` preserves the batch dimension even for a single review.

## What the two gates do

A GRU carries one hidden state between time steps. Its reset and update gates each produce 64 values between zero and one. Each coordinate can retain a different amount of history.

| Quantity | Role |
| --- | --- |
| Reset gate `r` | Scales the transformed previous state when building the candidate. |
| Candidate `n` | Proposes a new value for each coordinate using the current input and gated history. |
| Update gate `z` | Weights the previous state by `z` and the candidate by `1 - z`. |

For a previous value of **0.8** and a candidate of **−0.4**, the notebook varies the update gate while holding both values fixed.

| Update gate | 0.00 | 0.25 | 0.75 | 1.00 |
| --- | ---: | ---: | ---: | ---: |
| New hidden value | −0.40 | −0.10 | 0.50 | 0.80 |

## Matching a PyTorch GRU step

The notebook takes the first word of one review and starts with a previous state of 0.5 in every coordinate. PyTorch packs three blocks in reset, update and candidate order. The following calculation uses `layer = model.gru`, the embedded word `x` and the previous state `h0`.

```python
xr, xz, xn = F.linear(x[:, 0], layer.weight_ih_l0, layer.bias_ih_l0).chunk(3, dim=1)
hr, hz, hn = F.linear(h0, layer.weight_hh_l0, layer.bias_hh_l0).chunk(3, dim=1)
r = torch.sigmoid(xr + hr)
z = torch.sigmoid(xz + hz)
candidate = torch.tanh(xn + r * hn)
manual = (1 - z) * candidate + z * h0
```

In [PyTorch's GRU](https://docs.pytorch.org/docs/2.11/generated/torch.nn.GRU.html), the reset gate multiplies the recurrent projection **after** the matrix multiplication and bias addition. This places the recurrent candidate bias inside `r * hn`. The input candidate bias belongs to `xn`.

For the first coordinate in the recorded run, `z ≈ 0.479697` and `candidate ≈ 0.159194`. Mixing the candidate with 0.5 gives **0.322678**. The notebook checks all 64 coordinates against `nn.GRU` with `torch.testing.assert_close` before training. The check passed for this example.

## Parameter count

| Module | Dimensions | Parameters |
| --- | --- | ---: |
| Embedding | 10,000 × 100 | 1,000,000 |
| GRU input weights | 192 × 100 | 19,200 |
| GRU recurrent weights | 192 × 64 | 12,288 |
| GRU biases | 2 × 192 | 384 |
| Linear classifier | 64 weights and one bias | 65 |
| **Total** | Includes the fixed padding row | **1,031,937** |

The three GRU blocks each have 64 rows, giving 192 rows in each weight matrix. Together they use **31,872 recurrent parameters**. The LSTM uses four blocks and 42,496 recurrent parameters. The GRU saves 25% in the recurrent layer and about 1% across the entire model because both share the same embedding dimensions.
