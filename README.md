# EORE ML Game Therapy

## Project layout

- `notebooks/Emotion Graph/emotion_graph.py` contains the reusable `Emotion`
  and `EmotionGraph` classes.
- `notebooks/Model/emotion_classifier.py` contains local Qwen 3 inference and
  score validation.
- `data/youtube_comments.csv` contains the collected YouTube comments.
- `data/literary_sentences_2000.csv` contains 200 sampled passages from each of
  ten Project Gutenberg books.
- `data/labeled_emotions.csv` is a header-only template for human-rated examples.
- `data/youtube_comments.xlsx` is the spreadsheet copy of the source data.
- `notebooks/Compilers/` contains the data retrieval scripts.
- `notebooks/Data Inspection/` contains the dataset inspection notebooks.
- `notebooks/Emotion Graph/` and `notebooks/Model/` contain the graph and model
  code and their notebooks.

## Notebook setup

Open notebooks from their folders under `notebooks/`. Their setup cells locate
the project root and add the relevant code folders to Python's import path.
Inspection notebooks load CSV files from `data/`.

## Dataset generation

Run `python "notebooks/Compilers/Literature Sentence Compiler.py"` to download ten public
domain books from Project Gutenberg and write the reproducible, 2,000-row
sample to `data/literary_sentences_2000.csv`. Pass `--seed` to change the
random sample or `--output` to choose another CSV path.

Run `python "notebooks/Compilers/YouTube Comment Compilation.py" VIDEO_URL` to retrieve
comments and replies. Set the `YOUTUBE_API_KEY` environment variable first;
the script writes to `data/youtube_comments.csv` by default. Use `--output`,
`--min-likes`, and `--min-rows` to customize the export.

## Emotion labels

Add one labeled example per row to `data/labeled_emotions.csv`. Use numeric
valence and arousal scores from `-1` to `1`, where valence ranges from very
unpleasant to very pleasant and arousal ranges from very calm to very energized.
The template is intentionally empty until examples have been labeled.

## Qwen 3 inference

`Qwen3EmotionClassifier` defaults to `Qwen/Qwen3-0.6B`. Install compatible
versions of PyTorch, Transformers, and Jinja2 (`>=3.1.6` for the current chat
template API) in the active Python environment before loading the model. The
first run downloads the model; subsequent runs can use the cached files. For
example:

```python
import sys
from pathlib import Path

project_root = Path.cwd()
graph_dir = project_root / "notebooks" / "Emotion Graph"
model_dir = project_root / "notebooks" / "Model"
sys.path.insert(0, str(graph_dir))
sys.path.insert(0, str(model_dir))

from emotion_classifier import Qwen3EmotionClassifier
from emotion_graph import EmotionGraph

classifier = Qwen3EmotionClassifier()
graph = EmotionGraph()
classifier.add_to_graph("I am excited about the weekend!", graph)
graph.show()
```

The classifier returns normalized valence/arousal scores in `[-1, 1]` and
self-reported confidence values in `[0, 100]`. Confidence is not a calibrated
probability. Emotion markers use the average of both axis confidences: higher
confidence makes the point smaller. The classifier performs inference; it does
not fine-tune the model.

The Emotion Estimation Model notebook selects a fixed, seeded sample of 200
statements and scores each one in three runs. It computes each mean-pooled Qwen
hidden-state embedding once, caching vectors with their statement IDs, text
hashes, and model name. The notebook exports ratings/confidences and pairwise
comparisons of embedding cosine similarity versus valence/arousal cosine
similarity and Euclidean emotion-space distance, then creates an interactive
graph for each run. Cosine similarity for a neutral `[0, 0]` rating vector is
undefined and is excluded from that comparison. Identical greedy-decoding
runs are primarily a reproducibility check, not independent samples.
