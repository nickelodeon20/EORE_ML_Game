"""Evaluation helpers for Qwen emotion predictions and hand-labeled examples."""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline


EXPLORATORY_RADII = (3, 8)
MIN_CLUSTER_SIZE = 50
TOP_ERROR_COUNT = 20


def _spearman_correlation(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 2:
        return np.nan
    left_ranks = pd.Series(left[valid]).rank(method="average").to_numpy()
    right_ranks = pd.Series(right[valid]).rank(method="average").to_numpy()
    if np.std(left_ranks) == 0 or np.std(right_ranks) == 0:
        return np.nan
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def _regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {"RMSE": np.nan, "MAE": np.nan, "CCC": np.nan}

    error = predicted - actual
    denominator = (
        np.var(actual)
        + np.var(predicted)
        + (np.mean(actual) - np.mean(predicted)) ** 2
    )
    ccc = (
        2 * np.mean((actual - np.mean(actual)) * (predicted - np.mean(predicted)))
        / denominator
        if len(actual) > 1 and denominator > 0
        else np.nan
    )
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "CCC": float(ccc),
    }


def run_exploratory_analysis(
    scored_df,
    statement_ids,
    embedding_by_id,
    emotion_type,
    emotion_graph_type,
    project_root,
    run_tag,
):
    """Report four exploratory metrics and show interactive clusters at radii 3 and 8."""
    analysis_scores = scored_df.copy()
    if "prediction_status" in analysis_scores:
        analysis_scores = analysis_scores[
            analysis_scores["prediction_status"].fillna("ok") == "ok"
        ]
    run_ids = sorted(scored_df["run_id"].astype(int).unique())
    valid_ids_by_run = [
        set(
            analysis_scores.loc[
                analysis_scores["run_id"].astype(int) == run_id, "statement_id"
            ].astype(str)
        )
        for run_id in run_ids
    ]
    common_valid_ids = set.intersection(*valid_ids_by_run) if valid_ids_by_run else set()
    analysis_ids = np.asarray(
        [str(value) for value in statement_ids if str(value) in common_valid_ids],
        dtype=str,
    )
    if analysis_ids.size < 2:
        print("At least two valid predictions in every run are needed for exploratory analysis.")
        return pd.DataFrame(), analysis_ids

    pair_i, pair_j = np.triu_indices(analysis_ids.size, k=1)
    embedding_matrix = np.stack(
        [embedding_by_id[statement_id] for statement_id in analysis_ids]
    ).astype(float)
    embedding_norms = np.linalg.norm(embedding_matrix, axis=1)
    if not np.isfinite(embedding_matrix).all() or np.any(embedding_norms == 0):
        raise ValueError("Embeddings must be finite and non-zero for similarity analysis")
    normalized_embeddings = embedding_matrix / embedding_norms[:, None]
    embedding_similarity = normalized_embeddings @ normalized_embeddings.T

    metric_rows = []
    output_dir = Path(project_root) / "data" / "exploratory_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_tag_hash = hashlib.sha256(str(run_tag).encode("utf-8")).hexdigest()[:16]
    color_map = plt.get_cmap("tab20")

    for run_id in run_ids:
        run_df = analysis_scores[
            analysis_scores["run_id"].astype(int) == run_id
        ].copy()
        run_df["statement_id"] = run_df["statement_id"].astype(str)
        run_df = run_df.set_index("statement_id").loc[analysis_ids].reset_index()
        ratings = run_df[["valence", "arousal"]].to_numpy(dtype=float)
        if not np.isfinite(ratings).all() or np.any(np.abs(ratings) > 1):
            raise ValueError(f"Run {run_id} ratings must be finite and in [-1, 1]")
        coordinates = ratings * 100.0
        emotion_distance = np.linalg.norm(
            coordinates[:, None, :] - coordinates[None, :, :], axis=2
        )
        pair_cosine = embedding_similarity[pair_i, pair_j]
        pair_distance = emotion_distance[pair_i, pair_j]
        pair_proximity = 1 - pair_distance / (200 * np.sqrt(2))
        global_rho = _spearman_correlation(pair_cosine, pair_proximity)
        all_pair_median_distance = float(np.median(pair_distance))

        nearest_distances = []
        for statement_index in range(len(analysis_ids)):
            nearest = np.argsort(embedding_similarity[statement_index])[::-1]
            nearest = [index for index in nearest if index != statement_index][:3]
            nearest_distances.extend(
                emotion_distance[statement_index, index] for index in nearest
            )
        neighbor_delta = (
            float(np.median(nearest_distances) - all_pair_median_distance)
            if nearest_distances
            else np.nan
        )

        for radius in EXPLORATORY_RADII:
            raw_labels = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=float(radius),
                metric="euclidean",
                linkage="complete",
            ).fit_predict(coordinates)
            cluster_members = [
                np.flatnonzero(raw_labels == label)
                for label in sorted(np.unique(raw_labels))
                if np.sum(raw_labels == label) >= MIN_CLUSTER_SIZE
            ]
            cluster_labels = np.full(len(analysis_ids), -1, dtype=int)
            for cluster_index, members in enumerate(cluster_members):
                cluster_labels[members] = cluster_index
            within_mask = (
                (cluster_labels[pair_i] >= 0)
                & (cluster_labels[pair_i] == cluster_labels[pair_j])
            )
            within_cosine = pair_cosine[within_mask]
            between_cosine = pair_cosine[~within_mask]
            within_rho = _spearman_correlation(
                within_cosine, pair_proximity[within_mask]
            )
            cohesion_lift = (
                float(np.median(within_cosine) - np.median(between_cosine))
                if within_cosine.size and between_cosine.size
                else np.nan
            )
            metric_rows.append(
                {
                    "run_tag": str(run_tag),
                    "run_id": run_id,
                    "cluster_radius": radius,
                    "global_spearman_embedding_vs_emotion_proximity": global_rho,
                    "within_cluster_spearman_embedding_vs_emotion_proximity": within_rho,
                    "median_cluster_semantic_cohesion_lift": cohesion_lift,
                    "median_top3_neighbor_emotion_distance_delta": neighbor_delta,
                }
            )

            graph = emotion_graph_type(
                name=(
                    f"Run {run_id}: emotion clusters, radius {radius} graph units "
                    f"(minimum {MIN_CLUSTER_SIZE} statements)"
                )
            )
            emotions = []
            for index, row in enumerate(run_df.itertuples(index=False)):
                cluster_index = int(cluster_labels[index])
                color = (
                    color_map(cluster_index % 20)
                    if cluster_index >= 0
                    else "#9b9b9b"
                )
                emotions.append(
                    emotion_type(
                        x=float(coordinates[index, 0]),
                        y=float(coordinates[index, 1]),
                        color=color,
                        source_data=row.text,
                        embedding=embedding_matrix[index],
                        valence_confidence=float(row.valence_confidence),
                        arousal_confidence=float(row.arousal_confidence),
                        statement_id=str(row.statement_id),
                    )
                )
            graph.add_emotions(emotions)
            for cluster_index, members in enumerate(cluster_members):
                member_distances = emotion_distance[np.ix_(members, members)]
                medoid_index = int(members[np.argmin(member_distances.sum(axis=1))])
                center = coordinates[medoid_index]
                color = color_map(cluster_index % 20)
                graph.ax.add_patch(
                    plt.Circle(
                        center,
                        radius,
                        fill=False,
                        color=color,
                        linestyle="--",
                        linewidth=1.5,
                    )
                )
                graph.ax.scatter(
                    [center[0]],
                    [center[1]],
                    marker="*",
                    s=220,
                    color=[color],
                    edgecolors="white",
                    label=f"C{cluster_index + 1} (n={len(members)})",
                    zorder=10,
                )
            if cluster_members:
                graph.ax.legend(loc="best", fontsize=8)
            else:
                graph.ax.text(
                    0.02,
                    0.98,
                    f"No clusters with at least {MIN_CLUSTER_SIZE} statements",
                    transform=graph.ax.transAxes,
                    va="top",
                )
            graph.show_interactive()

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = output_dir / f"four_exploratory_metrics_{run_tag_hash}.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print("Four exploratory metrics (descriptive; not ground-truth accuracy):")
    display(metrics_df)
    print(f"Exploratory metrics saved to: {metrics_path}")
    return metrics_df, analysis_ids


def _confidence_weights(labels, axis):
    column = next(
        (
            candidate
            for candidate in (
                f"{axis}_confidence",
                "human_confidence",
                "confidence",
            )
            if candidate in labels.columns
        ),
        None,
    )
    if column is None:
        return None, None
    weights = pd.to_numeric(labels[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"{column} values must be finite and non-negative")
    mean_weight = float(weights.mean())
    if mean_weight <= 0:
        raise ValueError(f"{column} must contain at least one positive confidence score")
    return weights / mean_weight, column


def run_hand_label_evaluation(scored_df, project_root):
    """Compare Qwen to hand labels and evaluate a cross-validated TF-IDF/Ridge baseline."""
    labels_path = Path(project_root) / "data" / "labeled_emotions.csv"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Hand-label CSV not found: {labels_path}")
    labels = pd.read_csv(labels_path)
    required = {"text", "valence", "arousal"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(
            f"{labels_path.name} needs columns {sorted(required)}; missing {sorted(missing)}"
        )
    labels = labels.dropna(subset=["valence", "arousal"]).copy()
    if labels.empty:
        print(
            f"No hand-labeled rows yet in {labels_path}. Add text, valence, and "
            "arousal in [-1, 1]; optional confidence columns are supported."
        )
        return pd.DataFrame()
    labels["text"] = labels["text"].astype(str).str.strip()
    if labels["text"].eq("").any():
        raise ValueError("Hand-labeled text must not be blank")
    for axis in ("valence", "arousal"):
        labels[axis] = pd.to_numeric(labels[axis], errors="raise")
        if not np.isfinite(labels[axis]).all() or not labels[axis].between(-1, 1).all():
            raise ValueError(f"Hand-labeled {axis} values must be finite and in [-1, 1]")
    labels["_manual_row"] = np.arange(len(labels))

    if "statement_id" in labels.columns:
        if labels["statement_id"].isna().any():
            raise ValueError("If statement_id is provided, every hand-labeled row needs one")
        join_key = "statement_id"
        labels[join_key] = labels[join_key].astype(str)
    else:
        join_key = "text"
    if labels[join_key].duplicated().any():
        raise ValueError(
            f"Hand-labeled {join_key} values must be unique; use statement_id "
            "if identical text occurs more than once."
        )

    predictions = scored_df.copy()
    predictions[join_key] = predictions[join_key].astype(str)
    if join_key == "text":
        predictions[join_key] = predictions[join_key].str.strip()
    if "prediction_status" not in predictions:
        predictions["prediction_status"] = "ok"
    predictions["qwen_raw_valence"] = (
        predictions["raw_valence"]
        if "raw_valence" in predictions
        else predictions["valence"]
    )
    predictions["qwen_raw_arousal"] = (
        predictions["raw_arousal"]
        if "raw_arousal" in predictions
        else predictions["arousal"]
    )
    predictions = predictions[
        [
            join_key,
            "run_id",
            "valence",
            "arousal",
            "qwen_raw_valence",
            "qwen_raw_arousal",
            "prediction_status",
        ]
    ].rename(
        columns={
            "valence": "qwen_adjusted_valence",
            "arousal": "qwen_adjusted_arousal",
        }
    )
    paired = labels.merge(
        predictions, on=join_key, how="left", validate="one_to_many"
    )
    matched = paired[paired["run_id"].notna()].copy()
    fallback_count = int((matched["prediction_status"] == "fallback_zero").sum())
    usable = matched[matched["prediction_status"].fillna("ok") == "ok"].copy()
    print(
        f"Hand labels: {len(labels)}; matched Qwen predictions: {len(matched)}; "
        f"zero-fallback predictions excluded from accuracy metrics: {fallback_count}."
    )

    metric_rows = []

    def add_metrics(model_name, run_id, frame, valence_column, arousal_column):
        for axis, predicted_column in (
            ("valence", valence_column),
            ("arousal", arousal_column),
        ):
            actual = frame[axis].to_numpy(dtype=float)
            predicted = frame[predicted_column].to_numpy(dtype=float)
            values = _regression_metrics(actual, predicted)
            metric_rows.append(
                {
                    "model": model_name,
                    "run_id": run_id,
                    "axis": axis,
                    "n": int(
                        (np.isfinite(actual) & np.isfinite(predicted)).astype(int).sum()
                    ),
                    **values,
                }
            )

    texts = labels["text"].tolist()
    targets = labels[["valence", "arousal"]].to_numpy(dtype=float)
    oof_predictions = np.zeros_like(targets, dtype=float)
    oof_counts = np.zeros(len(labels), dtype=int)
    baseline_name = "TF-IDF + Ridge (repeated out-of-fold)"
    if len(labels) >= 5:
        weight_settings = {
            axis: _confidence_weights(labels, axis)
            for axis in ("valence", "arousal")
        }
        cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=43)
        for train_indices, test_indices in cv.split(np.arange(len(labels))):
            for axis_index, axis in enumerate(("valence", "arousal")):
                weights, _ = weight_settings[axis]
                model = Pipeline(
                    [
                        (
                            "tfidf",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                min_df=1,
                                max_features=20000,
                                sublinear_tf=True,
                            ),
                        ),
                        ("ridge", Ridge(alpha=1.0)),
                    ]
                )
                fit_args = (
                    {"ridge__sample_weight": weights[train_indices]}
                    if weights is not None
                    else {}
                )
                train_text = [texts[index] for index in train_indices]
                test_text = [texts[index] for index in test_indices]
                model.fit(
                    train_text,
                    targets[train_indices, axis_index],
                    **fit_args,
                )
                oof_predictions[test_indices, axis_index] += model.predict(test_text)
            oof_counts[test_indices] += 1
        oof_predictions /= oof_counts[:, None]
        labels["ridge_oof_valence"] = oof_predictions[:, 0]
        labels["ridge_oof_arousal"] = oof_predictions[:, 1]
        confidence_used = sorted(
            {
                column
                for _, column in weight_settings.values()
                if column is not None
            }
        )
        if confidence_used:
            baseline_name += " [confidence-weighted fit]"
        add_metrics(
            baseline_name + " (all labels)",
            "all",
            labels,
            "ridge_oof_valence",
            "ridge_oof_arousal",
        )
        print(
            "TF-IDF/Ridge uses five-fold cross-validation repeated five times; "
            f"human confidence columns used as training weights: {confidence_used or 'none'}. "
            "Confidence is not a text feature."
        )
    else:
        confidence_used = []
        print("At least five hand labels are required for the TF-IDF/Ridge baseline.")

    for run_id in sorted(usable["run_id"].astype(int).unique()):
        run_frame = usable[usable["run_id"].astype(int) == run_id].copy()
        add_metrics("Qwen raw", run_id, run_frame, "qwen_raw_valence", "qwen_raw_arousal")
        add_metrics(
            "Qwen confidence-adjusted",
            run_id,
            run_frame,
            "qwen_adjusted_valence",
            "qwen_adjusted_arousal",
        )
        if len(labels) >= 5:
            baseline_frame = labels.iloc[
                run_frame["_manual_row"].astype(int).unique()
            ]
            add_metrics(
                baseline_name + " (same labeled examples)",
                run_id,
                baseline_frame,
                "ridge_oof_valence",
                "ridge_oof_arousal",
            )

    metrics_df = pd.DataFrame(metric_rows)
    if not metrics_df.empty:
        print("Lower RMSE/MAE are better; higher CCC means stronger agreement.")
        display(metrics_df)

    evaluation_run_ids = sorted(usable["run_id"].astype(int).unique())
    evaluation_run_id = evaluation_run_ids[0] if evaluation_run_ids else None
    if len(labels) >= 5:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
        for ax, axis in zip(axes, ("valence", "arousal")):
            ax.scatter(
                labels[axis],
                labels[f"ridge_oof_{axis}"],
                alpha=0.65,
                label="TF-IDF/Ridge out-of-fold",
            )
            if evaluation_run_id is not None:
                run_frame = usable[
                    usable["run_id"].astype(int) == evaluation_run_id
                ]
                ax.scatter(
                    run_frame[axis],
                    run_frame[f"qwen_raw_{axis}"],
                    marker="x",
                    s=55,
                    label="Qwen raw",
                )
            ax.plot([-1, 1], [-1, 1], "k--", linewidth=1, label="Perfect agreement")
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
            ax.set_xlabel(f"Hand-labeled {axis}")
            ax.set_ylabel(f"Predicted {axis}")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle("Predicted vs. hand-labeled emotion coordinates")
        fig.tight_layout()
        plt.show()

    if evaluation_run_id is not None:
        run_frame = usable[usable["run_id"].astype(int) == evaluation_run_id].copy()
        fig, axes = plt.subplots(1, 2, figsize=(15, 9), constrained_layout=True)
        top_rows = []
        for ax, axis, predicted_column in zip(
            axes,
            ("valence", "arousal"),
            ("qwen_raw_valence", "qwen_raw_arousal"),
        ):
            errors = run_frame.copy()
            errors["absolute_error"] = (
                errors[predicted_column] - errors[axis]
            ).abs()
            top = errors.nlargest(min(TOP_ERROR_COUNT, len(errors)), "absolute_error")
            top = top.sort_values("absolute_error", ascending=True).reset_index(drop=True)
            top["axis"] = axis
            top_rows.append(top)
            bars = ax.barh(top[join_key].astype(str), top["absolute_error"])
            ax.set_title(f"Largest raw Qwen {axis} errors (top {len(top)})")
            ax.set_xlabel("Absolute error")
            ax.set_ylabel(join_key)
            note = ax.annotate(
                "",
                xy=(0, 0),
                xytext=(12, 12),
                textcoords="offset points",
                bbox={"boxstyle": "round", "fc": "white", "alpha": 0.9},
                arrowprops={"arrowstyle": "->"},
            )
            note.set_visible(False)

            def show_error_hover(
                event,
                ax=ax,
                bars=bars,
                rows=top,
                annotation=note,
                selected_axis=axis,
                selected_prediction=predicted_column,
                selected_join_key=join_key,
            ):
                if event.inaxes != ax:
                    return
                for bar, (_, detail) in zip(bars, rows.iterrows()):
                    if bar.contains(event)[0]:
                        text = str(detail["text"])
                        if len(text) > 220:
                            text = text[:217] + "..."
                        annotation.xy = (
                            bar.get_width(),
                            bar.get_y() + bar.get_height() / 2,
                        )
                        annotation.set_text(
                            f"{detail[selected_join_key]}\n"
                            f"Hand: {detail[selected_axis]:.3f}; "
                            f"Qwen: {detail[selected_prediction]:.3f}\n"
                            f"Absolute error: {detail['absolute_error']:.3f}\n{text}"
                        )
                        annotation.set_visible(True)
                        ax.figure.canvas.draw_idle()
                        return
                if annotation.get_visible():
                    annotation.set_visible(False)
                    ax.figure.canvas.draw_idle()

            fig.canvas.mpl_connect("motion_notify_event", show_error_hover)
        fig.suptitle(f"Interactive top-error examples for Qwen run {evaluation_run_id}")
        plt.show()
        print("Top-20 examples per axis (largest absolute raw-prediction errors):")
        display(
            pd.concat(top_rows, ignore_index=True)[
                [
                    join_key,
                    "axis",
                    "valence",
                    "arousal",
                    "qwen_raw_valence",
                    "qwen_raw_arousal",
                    "absolute_error",
                    "text",
                ]
            ]
        )
    return metrics_df
