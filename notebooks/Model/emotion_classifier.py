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

from emotion_graph import CIRCUMPLEX_REFERENCE_EMOTIONS, Emotion


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
REFERENCE_EMOTION_LABELS = frozenset(
    label for label, _ in CIRCUMPLEX_REFERENCE_EMOTIONS
)
VALID_EMOTION_LABELS = REFERENCE_EMOTION_LABELS | {"neutral"}
EMOTION_LABEL_DESCRIPTIONS = {
    "happy": "cheerful, pleased, and positive",
    "elated": "euphoric and intensely joyful",
    "excited": "enthusiastic, eager, and highly energized",
    "alert": "attentive, watchful, and ready to respond",
    "tense": "strained, uneasy, and unable to relax",
    "nervous": "worried, apprehensive, and uneasy",
    "stressed": "overwhelmed or pressured by demands",
    "upset": "distressed, troubled, or emotionally unsettled",
    "sad": "sorrowful, unhappy, or disappointed",
    "depressed": "deeply low, hopeless, or emotionally heavy",
    "lethargic": "sluggish, listless, and low in energy",
    "fatigued": "tired, weary, and exhausted",
    "calm": "peaceful, composed, and low in energy",
    "relaxed": "at ease, comfortable, and free of tension",
    "serene": "deeply tranquil, still, and undisturbed",
    "contented": "satisfied, comfortable, and quietly pleased",
}
LABEL_CONFIDENCE_MARGIN_SCALE = 0.1


class InvalidModelResponseError(ValueError):
    """Raised when a generated response is malformed or contains invalid scores."""


def _build_emotion_wedge_rubric():
    wedge_anchors = [[] for _ in range(8)]
    for label, angle_degrees in CIRCUMPLEX_REFERENCE_EMOTIONS:
        wedge_anchors[int(angle_degrees // 45)].append((label, angle_degrees))

    rubric_lines = []
    for wedge_index, anchors in enumerate(wedge_anchors):
        start_angle = wedge_index * 45
        end_angle = start_angle + 45
        midpoint = math.radians(start_angle + 22.5)
        valence_direction = (
            "pleasant" if math.cos(midpoint) > 0 else "unpleasant"
        )
        arousal_direction = (
            "activated" if math.sin(midpoint) > 0 else "deactivated"
        )
        anchor_descriptions = []
        for label, angle_degrees in anchors:
            angle = math.radians(angle_degrees)
            anchor_descriptions.append(
                f"{label} at {angle_degrees} degrees "
                f"(valence={math.cos(angle):+.3f}, "
                f"arousal={math.sin(angle):+.3f})"
            )
        rubric_lines.append(
            f"{start_angle}-{end_angle} degrees "
            f"({valence_direction}, {arousal_direction}): "
            + "; ".join(anchor_descriptions)
        )
    return "\n".join(rubric_lines)


EMOTION_WEDGE_RUBRIC = _build_emotion_wedge_rubric()
BASELINE_SYSTEM_PROMPT = (
    "Estimate the emotional valence and arousal expressed by the text. "
    "Valence is -1 (very unpleasant) to +1 (very pleasant). Arousal is -1 "
    "(very calm/low energy) to +1 (very energized/high energy). For each "
    "estimate, report your self-assessed confidence from 0 (not confident) "
    "to 100 (highly confident). Confidence is a subjective self-report, not "
    "a calibrated probability. Return only JSON with numeric valence and "
    "arousal values in [-1, 1], and numeric valence_confidence and "
    "arousal_confidence values in [0, 100]."
)
CIRCUMPLEX_SYSTEM_PROMPT = (
    "Estimate the emotional valence and arousal expressed by the supplied text. "
    "Valence is -1 (very unpleasant) to +1 (very pleasant); arousal is -1 "
    "(deactivated/low energy) to +1 (activated/high energy). Treat these as "
    "coordinates on the emotion graph: angle is measured counterclockwise from "
    "the positive valence axis, and the 8 wedges are 45 degrees wide. Use the "
    "wedge boundaries and reference anchors below to ground your choice:\n"
    f"{EMOTION_WEDGE_RUBRIC}\n"
    "The 16 named anchors are on the outer radius and indicate direction at "
    "maximum intensity, not a required score. Keep the point within radius 1 "
    "(sqrt(valence^2 + arousal^2) <= 1); use a smaller radius for milder "
    "emotion while preserving its direction. Choose the closest anchor as "
    "emotion_label, or neutral when the passage expresses little or no clear "
    "emotion. Base the label and scores only on evidence in the supplied text; "
    "do not invent missing context.\n"
    "Report valence_confidence and arousal_confidence separately. Confidence "
    "measures how clearly the text supports that axis, not emotional intensity "
    "and not a calibrated probability. Use 90-100 only for explicit, "
    "unambiguous evidence; 70-89 for clear evidence with some nuance; 40-69 "
    "for mixed or indirect evidence; and 0-39 for little, absent, or conflicting "
    "evidence. Lower confidence for ambiguity, irony, mixed cues, or missing "
    "context, even when you can make a best-estimate score. Return only JSON "
    "with string emotion_label and numeric valence, arousal, "
    "valence_confidence, and arousal_confidence."
)
SYSTEM_PROMPTS = {
    "baseline": BASELINE_SYSTEM_PROMPT,
    "circumplex": CIRCUMPLEX_SYSTEM_PROMPT,
}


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


def closest_emotion_label(text_embedding, label_embeddings):
    """Choose the closest label using cosine similarity and a margin heuristic."""
    if (
        not isinstance(label_embeddings, dict)
        or set(label_embeddings) != REFERENCE_EMOTION_LABELS
    ):
        raise ValueError("Label embeddings must contain exactly the 16 reference labels")

    ranked = sorted(
        (
            (label, cosine_similarity(text_embedding, label_embeddings[label]))
            for label in sorted(REFERENCE_EMOTION_LABELS)
        ),
        key=lambda item: (-item[1], item[0]),
    )
    closest_label, closest_cosine = ranked[0]
    margin = closest_cosine - ranked[1][1]
    confidence = (
        100
        * np.clip(closest_cosine, 0, 1)
        * np.clip(margin / LABEL_CONFIDENCE_MARGIN_SCALE, 0, 1)
    )
    return {
        "closest_label": closest_label,
        "closest_label_cosine": closest_cosine,
        "closest_label_margin": margin,
        "closest_label_confidence": float(confidence),
    }


def confidence_weighted_emotion_scores(scores):
    """Shrink uncertain axes toward neutral and report normalized intensity."""
    fields = ("valence", "arousal", "valence_confidence", "arousal_confidence")
    if any(
        isinstance(scores[field], bool)
        or not isinstance(scores[field], (int, float, np.number))
        for field in fields
    ):
        raise ValueError("Emotion scores and confidences must be numeric")
    valence, arousal, valence_confidence, arousal_confidence = (
        float(scores[field]) for field in fields
    )
    values = (valence, arousal, valence_confidence, arousal_confidence)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Emotion scores and confidences must be finite")
    if not -1 <= valence <= 1 or not -1 <= arousal <= 1:
        raise ValueError("Valence and arousal must be in [-1, 1]")
    if not 0 <= valence_confidence <= 100 or not 0 <= arousal_confidence <= 100:
        raise ValueError("Axis confidences must be in [0, 100]")

    weighted_valence = valence * valence_confidence / 100
    weighted_arousal = arousal * arousal_confidence / 100
    intensity_scale = math.sqrt(2)
    return {
        "raw_valence": valence,
        "raw_arousal": arousal,
        "valence": weighted_valence,
        "arousal": weighted_arousal,
        "intensity_raw": math.hypot(valence, arousal) / intensity_scale,
        "intensity_confidence_adjusted": (
            math.hypot(weighted_valence, weighted_arousal) / intensity_scale
        ),
    }


def parse_emotion_scores(response, method="circumplex"):
    """Parse and validate scores for the selected scoring method."""
    if method not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown scoring method: {method}")

    match = re.search(r"\{[^{}]*\}", response, flags=re.DOTALL)
    if match is None:
        raise InvalidModelResponseError("Model response did not contain a JSON object")

    try:
        result = json.loads(match.group())
    except json.JSONDecodeError as error:
        raise InvalidModelResponseError("Model response contained invalid JSON") from error

    scores = {}
    if method == "circumplex":
        emotion_label = result.get("emotion_label")
        if not isinstance(emotion_label, str):
            raise InvalidModelResponseError("emotion_label must be a string")
        emotion_label = emotion_label.strip().lower()
        if emotion_label not in VALID_EMOTION_LABELS:
            raise InvalidModelResponseError(
                f"emotion_label must be one of {sorted(VALID_EMOTION_LABELS)}"
            )
        scores["emotion_label"] = emotion_label
    else:
        scores["emotion_label"] = None

    for axis in ("valence", "arousal"):
        value = result.get(axis)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidModelResponseError(f"{axis} must be a number")
        try:
            value = float(value)
        except OverflowError as error:
            raise InvalidModelResponseError(
                f"{axis} must be a finite number in [-1, 1]"
            ) from error
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise InvalidModelResponseError(
                f"{axis} must be a finite number in [-1, 1]"
            )
        scores[axis] = value

    if (
        method == "circumplex"
        and math.hypot(scores["valence"], scores["arousal"]) > 1
    ):
        raise InvalidModelResponseError(
            "The valence/arousal point must be within radius 1"
        )

    for axis in ("valence_confidence", "arousal_confidence"):
        value = result.get(axis)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidModelResponseError(f"{axis} must be a number")
        try:
            value = float(value)
        except OverflowError as error:
            raise InvalidModelResponseError(
                f"{axis} must be a finite number in [0, 100]"
            ) from error
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise InvalidModelResponseError(
                f"{axis} must be a finite number in [0, 100]"
            )
        scores[axis] = value
    return scores


def _validate_guidance_scores(scores, description):
    if not isinstance(scores, dict):
        raise TypeError(f"{description} must be a mapping of valence and arousal")

    validated = {}
    for axis in ("valence", "arousal"):
        value = scores.get(axis)
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.number)
        ):
            raise ValueError(f"{description} {axis} must be numeric")
        value = float(value)
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError(f"{description} {axis} must be finite and in [-1, 1]")
        validated[axis] = value
    return validated


def _build_ridge_guidance_messages(
    text,
    ridge_scores,
    reference_examples,
    method="circumplex",
):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if method not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown scoring method: {method}")
    if not isinstance(reference_examples, (list, tuple)) or len(reference_examples) > 3:
        raise ValueError("Provide a list of zero to three training examples")

    validated_ridge_scores = _validate_guidance_scores(
        ridge_scores,
        "Ridge estimate",
    )
    serialized_examples = []
    target_text_key = text.strip().casefold()
    for index, example in enumerate(reference_examples, start=1):
        if not isinstance(example, dict):
            raise TypeError(f"Training example {index} must be a mapping")
        example_text = example.get("text")
        if not isinstance(example_text, str) or not example_text.strip():
            raise ValueError(f"Training example {index} must include non-empty text")
        if example_text.strip().casefold() == target_text_key:
            raise ValueError("A training example must not duplicate the target text")
        human_scores = _validate_guidance_scores(
            example,
            f"Training example {index}",
        )
        serialized_examples.append(
            {
                "text": example_text.strip(),
                "human_valence": human_scores["valence"],
                "human_arousal": human_scores["arousal"],
            }
        )

    context = {
        "ridge_candidate_estimate": validated_ridge_scores,
        "similar_human_labeled_training_examples": serialized_examples,
    }
    guided_system_prompt = (
        SYSTEM_PROMPTS[method]
        +         "\n\nA Ridge candidate estimate and up to three similar human-labeled "
        "training examples may be supplied as calibration references. They may be "
        "wrong. Use the examples to understand how the human labeler applies "
        "the scale, but independently judge the target text and override the "
        "Ridge estimate when the text supports a different score. The "
        "references do not describe the target text."
    )
    user_content = (
        "/no_think\n"
        "Calibration references (JSON):\n"
        f"{json.dumps(context, ensure_ascii=False)}\n"
        "Target text (JSON string):\n"
        f"{json.dumps(text, ensure_ascii=False)}"
    )
    return [
        {"role": "system", "content": guided_system_prompt},
        {"role": "user", "content": user_content},
    ]


def _generate_emotion_scores(classifier, messages, method):
    prompt = classifier.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = classifier.tokenizer(prompt, return_tensors="pt").to(classifier.device)
    generated = classifier.model.generate(
        **inputs,
        max_new_tokens=classifier.max_new_tokens,
        do_sample=False,
        pad_token_id=classifier.tokenizer.eos_token_id,
    )
    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    response = classifier.tokenizer.decode(new_tokens, skip_special_tokens=True)
    return parse_emotion_scores(response, method=method)


def classify_with_ridge_guidance(
    classifier,
    text,
    ridge_scores,
    reference_examples,
    method="circumplex",
):
    """Classify text with Ridge scores and training-only human examples as context."""
    messages = _build_ridge_guidance_messages(
        text,
        ridge_scores,
        reference_examples,
        method=method,
    )
    return _generate_emotion_scores(classifier, messages, method)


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

    def classify(self, text, method="circumplex"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if method not in SYSTEM_PROMPTS:
            raise ValueError(f"Unknown scoring method: {method}")

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPTS[method],
            },
            {
                "role": "user",
                "content": f"/no_think\nText to classify:\n{text}",
            },
        ]
        return _generate_emotion_scores(self, messages, method)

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

    def embed_emotion_label_prototypes(self):
        """Embed descriptions for the 16 circumplex reference emotion labels."""
        if set(EMOTION_LABEL_DESCRIPTIONS) != REFERENCE_EMOTION_LABELS:
            raise ValueError("Emotion label descriptions must match the 16 reference labels")
        return {
            label: self.embed_text(f"An emotion that feels {description}.")
            for label, description in EMOTION_LABEL_DESCRIPTIONS.items()
        }

    def embedding_cosine_similarity(self, text_a, text_b):
        """Compare two texts using this model's mean-pooled hidden states."""
        return cosine_similarity(self.embed_text(text_a), self.embed_text(text_b))

    def classify_to_emotion(
        self, text, color="white", size=None, embedding=None, method="circumplex"
    ):
        """Return a graph Emotion, scaling scores to [-100, 100]."""
        scores = self.classify(text, method=method)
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

    def add_to_graph(
        self, text, graph, color="white", size=None, embedding=None,
        method="circumplex",
    ):
        """Classify text and add its point to an existing EmotionGraph."""
        emotion = self.classify_to_emotion(
            text,
            color=color,
            size=size,
            embedding=embedding,
            method=method,
        )
        return graph.add_emotion(emotion)
