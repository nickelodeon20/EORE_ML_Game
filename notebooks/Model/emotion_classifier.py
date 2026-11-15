"""Qwen 3 text-to-valence/arousal inference helpers.

Install ``torch`` and ``transformers`` to load a local Hugging Face model.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

EMOTION_GRAPH_DIR = Path(__file__).resolve().parents[1] / "Emotion Graph"
if str(EMOTION_GRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(EMOTION_GRAPH_DIR))

from emotion_graph import Emotion


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def cosine_similarity(embedding_a, embedding_b):
    """Return cosine similarity for two equally sized embedding vectors."""
    vector_a = np.asarray(embedding_a, dtype=float).reshape(-1)
    vector_b = np.asarray(embedding_b, dtype=float).reshape(-1)

    if vector_a.size == 0 or vector_a.shape != vector_b.shape:
        raise ValueError("Embeddings must be non-empty vectors of equal size")
    if not np.isfinite(vector_a).all() or not np.isfinite(vector_b).all():
        raise ValueError("Embeddings must contain only finite values")

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector")

    return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))


def parse_emotion_scores(response):
    """Parse and validate ratings and confidence values from a Qwen response."""
    match = re.search(r"\{[^{}]*\}", response, flags=re.DOTALL)
    if match is None:
        raise ValueError("Model response did not contain a JSON object")

    try:
        result = json.loads(match.group())
    except json.JSONDecodeError as error:
        raise ValueError("Model response contained invalid JSON") from error

    scores = {}
    for axis in ("valence", "arousal"):
        value = result.get(axis)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{axis} must be a number")
        value = float(value)
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError(f"{axis} must be a finite number in [-1, 1]")
        scores[axis] = value

    for axis in ("valence_confidence", "arousal_confidence"):
        value = result.get(axis)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{axis} must be a number")
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"{axis} must be a finite number in [0, 100]")
        scores[axis] = value
    return scores


class Qwen3EmotionClassifier:
    """Run local Qwen 3 inference and map scores to the EmotionGraph scale."""

    def __init__(self, model_name=DEFAULT_MODEL, device=None, max_new_tokens=128):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "Qwen inference requires torch and transformers. "
                "Install them in the active Python environment first."
            ) from error

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def classify(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        messages = [
            {
                "role": "system",
                "content": (
                    "Estimate the emotional valence and arousal expressed by the "
                    "text. Valence is -1 (very unpleasant) to +1 (very pleasant). "
                    "Arousal is -1 (very calm/low energy) to +1 "
                    "(very energized/high energy). For each estimate, report your "
                    "self-assessed confidence from 0 (not confident) to 100 "
                    "(highly confident). Confidence is a subjective self-report, "
                    "not a calibrated probability. Return only JSON with numeric "
                    '"valence" and "arousal" values in [-1, 1], and numeric '
                    '"valence_confidence" and "arousal_confidence" values in [0, 100].'
                ),
            },
            {
                "role": "user",
                "content": f"/no_think\nText to classify:\n{text}",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = generated[0, inputs["input_ids"].shape[1] :]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return parse_emotion_scores(response)

    def embed_text(self, text):
        """Return a mean-pooled final-layer Qwen hidden-state embedding.

        This is a practical comparison vector, not a separately trained
        sentence embedding. For semantic similarity search, use a dedicated
        embedding model instead.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        import torch

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )
            token_embeddings = outputs.hidden_states[-1]
            mask = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
            embedding = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        return embedding[0].detach().float().cpu().numpy()

    def embedding_cosine_similarity(self, text_a, text_b):
        """Compare two texts using this model's mean-pooled hidden states."""
        return cosine_similarity(self.embed_text(text_a), self.embed_text(text_b))

    def classify_to_emotion(self, text, color="white", size=None, embedding=None):
        """Return a graph Emotion, scaling scores to [-100, 100]."""
        scores = self.classify(text)
        return Emotion(
            x=100 * scores["valence"],
            y=100 * scores["arousal"],
            color=color,
            size=size,
            source_data=text,
            embedding=embedding,
            valence_confidence=scores["valence_confidence"],
            arousal_confidence=scores["arousal_confidence"],
        )

    def add_to_graph(self, text, graph, color="white", size=None, embedding=None):
        """Classify text and add its point to an existing EmotionGraph."""
        emotion = self.classify_to_emotion(
            text,
            color=color,
            size=size,
            embedding=embedding,
        )
        return graph.add_emotion(emotion)
