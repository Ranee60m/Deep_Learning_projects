# Animal Face Classification with PyTorch & Grad-CAM

I trained a two-layer convolutional network from scratch to classify animal faces as **cat**, **dog**, or **wild**. It correctly classified **717 of 750 test images (95.60%)** and achieved a **macro F1 of 0.956**.

The most confident mistake was a dog classified as a cat with a **99.96%** softmax score. I used Grad-CAM to compare the regions associated with each class and investigate where the model went wrong.

[Open the notebook](animal-faces-pytorch-cnn-grad-cam.ipynb) · [Get the AFHQ dataset](https://www.kaggle.com/datasets/andrewmvd/animal-faces) · [Run on Kaggle](#run-on-kaggle)

## Where the model struggled

![A dog classified as a cat at 99.96% confidence, with cat and dog Grad-CAM overlays](assets/gradcam.png)


All three of the model’s highest-confidence errors were **cat** predictions. Two were dogs and one was a wild animal. Across the test set, the model identified 247 of 250 cats but incorrectly labeled 18 other animals as cats. That explains why cats had the highest recall and lowest precision.

| Class | Precision | Recall | F1 | Correct / total |
| --- | ---: | ---: | ---: | ---: |
| Cat | 0.932 | 0.988 | 0.959 | 247 / 250 |
| Dog | 0.971 | 0.944 | 0.957 | 236 / 250 |
| Wild | 0.967 | 0.936 | 0.951 | 234 / 250 |

![Confusion matrix for the 750 test images](assets/confusion.png)


### What the heatmaps show

For each selected error, I generated two Grad-CAM maps from the final convolutional block. One uses the predicted class score and the other uses the true class score. Each map has its own intensity scale, so compare the highlighted locations rather than the brightness across maps.

The average top softmax score was **96.49%** for correct predictions and **76.74%** for errors. The high-confidence mistakes show why a large score alone cannot guarantee a correct prediction. The maps suggest regions worth investigating, but cannot establish the cause of an error.

## Data and training

I kept all **14,630** AFHQ training images and split the supplied validation folder equally by class into **750 validation** and **750 test** images using seed 42. The reported results apply to this project-specific split.

Images were converted to RGB, resized to 64 × 64, and standardized using channel statistics computed on the training set alone.

| Stage | Operations | Output per image |
| --- | --- | --- |
| Block 1 | 3 × 3 convolution, BatchNorm, ReLU, max pooling | 12 × 31 × 31 |
| Block 2 | Padded 3 × 3 convolution, BatchNorm, ReLU, average pooling | 24 × 15 × 15 |
| Classifier | Flatten, 32-unit dense layer, ReLU, linear output | 3 logits |

I trained for five epochs using Adam, a learning rate of 0.001, batches of 64, and cross-entropy loss. **Epoch 4** achieved the highest validation accuracy (**95.47%**). The notebook restores that checkpoint for test evaluation.

![Training and validation loss and accuracy over five epochs](assets/curves.png)


## Run on Kaggle

1. Download the [notebook](animal-faces-pytorch-cnn-grad-cam.ipynb) and import it into Kaggle.
2. Attach [Animal Faces](https://www.kaggle.com/datasets/andrewmvd/animal-faces). The notebook looks for an `afhq` directory containing `train` and `val`.
3. Enable a GPU if available. Keep `WEIGHTS = None` to train from scratch, or set it to the path of a compatible PyTorch state dictionary.
4. Run the cells in order. Training saves `best_animal_cnn.pth` and `learning_history.csv`. Evaluation exports per-image predictions, class metrics, figures, and run metadata to `/kaggle/working`.

**Optional external photos** — Attach a dataset whose path contains `external-image`. Section 13 processes JPEG, PNG, and WebP files and displays predictions alongside Grad-CAM overlays.

## Scope and limitations

AFHQ contains cropped faces. Performance may change with distant animals, busy backgrounds, or unfamiliar species. The classifier always chooses one of three labels, even for an unrelated image. The 17 external photos in the notebook are qualitative examples and are excluded from the reported test accuracy.

**Tools** · Python, PyTorch, Torchvision, NumPy, Pandas, Matplotlib, Pillow
