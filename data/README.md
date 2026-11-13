# EORE ML Game Therapy

## Project layout

- `emotion_graph.py` contains the reusable `Emotion` and `EmotionGraph` classes.
- `emotion_classifier.py` contains local Qwen 3 inference and score validation.
- `data/youtube_comments.csv` contains the collected YouTube comments.
- `data/literary_sentences_2000.csv` contains 200 sampled passages from each of
  ten Project Gutenberg books.
- `data/labeled_emotions.csv` is a header-only template for human-rated examples.
- `data/youtube_comments.xlsx` is the spreadsheet copy of the source data.
- `notebooks/` contains the data retrieval scripts and inspection notebooks.

## Notebook setup

Open notebooks from the `notebooks` folder. The graph notebook imports the
classes from `emotion_graph.py`; the inspection notebooks read CSV files from
`data/`.

## Dataset generation

Run `python "notebooks/Literature Sentence Data.py"` to download ten public
domain books from Project Gutenberg and write the reproducible, 2,000-row
sample to `data/literary_sentences_2000.csv`. Pass `--seed` to change the
random sample or `--output` to choose another CSV path.

Run `python "notebooks/YouTube Dataset Compilation.py" VIDEO_URL` to retrieve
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
versions of PyTorch and Transformers in the active Python environment before
loading the model. The first run downloads the model; subsequent runs can use
the cached files. For example:

```python
from emotion_classifier import Qwen3EmotionClassifier
from emotion_graph import EmotionGraph

classifier = Qwen3EmotionClassifier()
graph = EmotionGraph()
classifier.add_to_graph("I am excited about the weekend!", graph)
graph.show()
```

The classifier returns normalized valence/arousal scores and maps them to the
graph's `[-100, 100]` coordinates. It performs inference; it does not fine-tune
the model.
