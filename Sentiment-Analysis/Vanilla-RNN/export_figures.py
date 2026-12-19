"""Refresh the four result images from saved notebook outputs, without training."""

import base64
import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "imdb-movie-review-sentiment-analysis-rnn-pytorch.ipynb"
ASSETS = HERE / "assets"
INK, MUTED, TEAL, PAPER = "#10263d", "#425e74", "#087568", "#f3f7f9"


def read_results(path):
    """Kaggle and Jupyter may store multiline fields as strings or lists."""
    plots = {}
    reviews = []
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        stream = []
        for output in cell.get("outputs", []):
            if output["output_type"] == "error":
                raise ValueError("Resolve notebook errors before exporting.")
            image = output.get("data", {}).get("image/png")
            if image:
                if "ConfusionMatrixDisplay" in source:
                    plots["confusion.png"] = base64.b64decode("".join(image))
                elif "history[" in source:
                    plots["training.png"] = base64.b64decode("".join(image))
            if output.get("name") == "stdout":
                stream.append("".join(output["text"]))
        # Jupyter can split one prediction across several stream outputs.
        if "predict_sentiment(" in source:
            reviews.extend(re.findall(
                r"Review: (.+)\nPrediction: (Positive|Negative)\nPositive probability: (\d+\.\d+)%",
                "".join(stream),
            ))
    if len(plots) != 2 or not reviews:
        raise ValueError("Save the two plots and the custom review outputs in the notebook.")
    if not all(0 <= float(score) <= 100 for _, _, score in reviews):
        raise ValueError("Positive scores must be percentages between 0 and 100.")
    return plots, reviews


def plot_example(review, label, score):
    """Show how the first example passes through the 100 → 64 → 1 model."""
    fig = plt.figure(figsize=(16, 4.2), facecolor=PAPER)
    words = re.findall("[a-z']+", re.sub(r"<[^>]+>", " ", review.lower()))[-150:]

    def label_at(x, y, text, size, color=INK, **kwargs):
        fig.text(x, y, text, ha="center", va="center", color=color, fontsize=size, **kwargs)

    for x, title, caption in [
        (.125, "Movie review", f"{len(words)} tokens"),
        (.375, "Embeddings", "100 values per token"),
        (.625, "Vanilla RNN", "64 hidden units"),
        (.875, "Prediction", "Positive score"),
    ]:
        label_at(x, .86, title, 22, weight="bold")
        label_at(x, .14, caption, 17, MUTED)
    for x in (.25, .50, .75):
        label_at(x, .50, "⟶", 36, MUTED)
    label_at(.125, .50, textwrap.fill(f"“{review}”", 19), 17, weight="bold", linespacing=1.6)
    for y, token, index in [(.64, words[0], 1), (.36, words[-1], len(words))]:
        label_at(.375, y, f"{token}   →   $x_{{{index}}}$", 20, TEAL, weight="bold")
    label_at(.375, .51, "⋮", 21, MUTED)
    label_at(.625, .54, rf"$h_1 \rightarrow h_2 \rightarrow \cdots \rightarrow h_{{{len(words)}}}$",
             25, TEAL)
    label_at(.625, .37, "Last valid state", 16, MUTED)
    label_at(.875, .50, f"{label}\n{score}%", 25, "white", weight="bold", linespacing=1.4,
             bbox=dict(boxstyle="round,pad=.8", fc=INK, ec="none"))
    fig.savefig(ASSETS / "vanilla-rnn.png", dpi=100)
    plt.close(fig)


def plot_scores(reviews):
    fig, ax = plt.subplots(figsize=(14, 1.05 * len(reviews) + 1.5), facecolor="white")
    bottom, top = .10, .81
    fig.subplots_adjust(left=.47, right=.775, bottom=bottom, top=top)
    fig.text(.035, .89, "How positive is each review?", size=21, color=INK, weight="bold")
    fig.text(.47, .89, "Positive score", size=15, color=INK, weight="bold")
    fig.text(.925, .89, "Prediction", size=15, color=INK, weight="bold", ha="center")
    for row, (review, label, score) in enumerate(reviews):
        color = TEAL if label == "Positive" else "#8b4523"
        y = top - (top - bottom) * (row + .5) / len(reviews)
        fig.text(.035, y, textwrap.fill(review, 55), color=INK, size=14, va="center")
        ax.barh(row, 100, height=.20, color="#e7edf1")
        ax.barh(row, float(score), height=.20, color=color)
        fig.text(.817, y, f"{score}%", color=INK, size=13, ha="center", va="center")
        fig.text(.925, y, label, color=color, size=14, ha="center", va="center", weight="bold")
    ax.axvline(50, color=MUTED, ls="--", lw=1.5)
    ax.set(xlim=(0, 100), ylim=(len(reviews) - .5, -.5), yticks=[],
           xticks=[0, 50, 100], xticklabels=["0%", "50% threshold", "100%"])
    ax.tick_params(length=0, colors=MUTED, labelsize=13)
    ax.spines[:].set_visible(False)
    fig.savefig(ASSETS / "custom-predictions.webp", dpi=120, pil_kwargs={"lossless": True})
    plt.close(fig)


if __name__ == "__main__":
    plots, reviews = read_results(NOTEBOOK)
    if not re.search("[a-z']", reviews[0][0].lower()):
        raise ValueError("Choose an English sentence as the first example.")
    for name, data in plots.items():
        (ASSETS / name).write_bytes(data)
    plot_example(*reviews[0])
    plot_scores(reviews)
