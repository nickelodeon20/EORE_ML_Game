"""Emotion points and the Circumplex-style graph used to visualize them."""

from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np


CIRCUMPLEX_REFERENCE_EMOTIONS = (
    ("happy", 15),
    ("elated", 30),
    ("excited", 60),
    ("alert", 75),
    ("tense", 105),
    ("nervous", 120),
    ("stressed", 150),
    ("upset", 165),
    ("sad", 195),
    ("depressed", 210),
    ("lethargic", 240),
    ("fatigued", 255),
    ("calm", 285),
    ("relaxed", 300),
    ("serene", 330),
    ("contented", 345),
)


def confidence_to_marker_size(
    valence_confidence,
    arousal_confidence,
    min_size=20,
    max_size=200,
):
    """Map average 0-100 axis confidence to a smaller, clearer marker."""
    confidence_values = (valence_confidence, arousal_confidence)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.number))
        or not np.isfinite(value)
        or not 0 <= value <= 100
        for value in confidence_values
    ):
        raise ValueError("Axis confidences must be finite numbers in [0, 100]")
    if (
        isinstance(min_size, bool)
        or isinstance(max_size, bool)
        or not np.isfinite(min_size)
        or not np.isfinite(max_size)
        or min_size <= 0
        or max_size < min_size
    ):
        raise ValueError("Marker sizes must be finite, positive, and ordered")

    average_confidence = (float(valence_confidence) + float(arousal_confidence)) / 2
    return max_size - (average_confidence / 100) * (max_size - min_size)


class Emotion:
    def __init__(
        self,
        x=0,
        y=0,
        color="",
        size=None,
        source_data=None,
        embedding=None,
        valence_confidence=None,
        arousal_confidence=None,
        statement_id=None,
    ):
        if (valence_confidence is None) != (arousal_confidence is None):
            raise ValueError("Both axis confidence values must be provided together")

        self.x = x
        self.y = y
        self.color = color
        if size is None:
            size = (
                confidence_to_marker_size(valence_confidence, arousal_confidence)
                if valence_confidence is not None
                else 50
            )
        self.size = size
        self.source_data = source_data
        self.embedding = embedding
        self.valence_confidence = valence_confidence
        self.arousal_confidence = arousal_confidence
        self.statement_id = statement_id
        self.artist = None

    def draw(self, ax):
        self.artist = ax.scatter(self.x, self.y, c=self.color, s=self.size)

    def distance_to(self, other):
        return np.hypot(self.x - other.x, self.y - other.y)


class EmotionGraph:
    def __init__(
        self,
        name="Base Emotion Ordinate Graphing Space",
        x_axis_name="Valence",
        y_axis_name="Arousal",
    ):
        self.name = name
        self.x_axis_name = x_axis_name
        self.y_axis_name = y_axis_name
        self._next_pid = 1
        self._selected_emotion = None
        self._x_filter_operator = "any"
        self._x_filter_threshold = 0.0
        self._y_filter_operator = "any"
        self._y_filter_threshold = 0.0
        self.RADIUS = 100
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.patch.set_facecolor("black")
        self.ax.set_facecolor("black")

        self.points = self.ax.scatter([], [], picker=6, zorder=5)
        self.annotation = self.ax.annotate(
            "",
            xy=(0, 0),
            xytext=(8, 8),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "white", "alpha": 0.9},
            arrowprops={"arrowstyle": "->"},
        )
        self.annotation.set_visible(False)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.fig.canvas.mpl_connect("pick_event", self._on_pick)

        self.emotion_list = []
        self._draw_background()

    def _draw_background(self):
        from matplotlib.colors import hsv_to_rgb

        x = np.linspace(-self.RADIUS, self.RADIUS, 500)
        y = np.linspace(-self.RADIUS, self.RADIUS, 500)
        X, Y = np.meshgrid(x, y)

        radius = np.sqrt(X**2 + Y**2)
        angle = np.arctan2(Y, X)
        hue = (angle + np.pi) / (2 * np.pi)
        hsv = np.dstack((hue, np.ones_like(hue), radius / self.RADIUS))
        rgb = hsv_to_rgb(hsv)
        rgb[radius > self.RADIUS] = 0

        self.ax.imshow(
            rgb,
            extent=[
                -self.RADIUS,
                self.RADIUS,
                -self.RADIUS,
                self.RADIUS,
            ],
            origin="lower",
        )

        for radius in [20, 40, 60, 80, 100]:
            self.ax.add_patch(
                plt.Circle(
                    (0, 0),
                    radius,
                    fill=False,
                    color="black" if radius == self.RADIUS else "darkgrey",
                    linewidth=2 if radius == self.RADIUS else 1,
                )
            )

        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            self.ax.plot(
                [0, self.RADIUS * np.cos(angle)],
                [0, self.RADIUS * np.sin(angle)],
                color="darkgrey",
            )

        self.reference_emotion_points = {}
        for label, angle_degrees in CIRCUMPLEX_REFERENCE_EMOTIONS:
            angle = np.deg2rad(angle_degrees)
            x = self.RADIUS * np.cos(angle)
            y = self.RADIUS * np.sin(angle)
            self.reference_emotion_points[label] = (float(x), float(y))
            self.ax.scatter(
                [x],
                [y],
                marker="^",
                s=65,
                facecolor="#ffe16b",
                edgecolor="black",
                linewidth=0.8,
                zorder=8,
            )
            self.ax.annotate(
                label,
                (x, y),
                xytext=(-10 * np.cos(angle), -10 * np.sin(angle)),
                textcoords="offset points",
                horizontalalignment="center",
                verticalalignment="center",
                color="white",
                fontsize=8,
                path_effects=[
                    path_effects.withStroke(linewidth=2, foreground="black")
                ],
                zorder=9,
            )

        self.ax.set_xlim(-110, 110)
        self.ax.set_ylim(-110, 110)
        self.ax.set_aspect("equal")
        self.ax.set_title(self.name, color="white")
        self.ax.set_xlabel(self.x_axis_name, color="white")
        self.ax.set_ylabel(self.y_axis_name, color="white")
        self.ax.tick_params(colors="white")
        for spine in self.ax.spines.values():
            spine.set_edgecolor("white")

    def add_emotion(self, emotion):
        if emotion in self.emotion_list:
            raise ValueError("Emotion is already on this Graph")

        emotion.pid = self._next_pid
        self._next_pid += 1
        self.emotion_list.append(emotion)
        self._refresh_points()
        return emotion

    def add_emotions(self, emotions):
        """Add multiple emotions with one graph refresh."""
        emotions = list(emotions)
        if len({id(emotion) for emotion in emotions}) != len(emotions):
            raise ValueError("Emotion is duplicated in the input")
        if any(emotion in self.emotion_list for emotion in emotions):
            raise ValueError("Emotion is already on this Graph")

        for emotion in emotions:
            emotion.pid = self._next_pid
            self._next_pid += 1
            self.emotion_list.append(emotion)
        if emotions:
            self._refresh_points()
        return emotions

    def remove_emotion(self, emotion):
        if emotion not in self.emotion_list:
            raise ValueError("Emotion is not present in this Graph")

        if emotion is self._selected_emotion:
            self._selected_emotion = None
        self.emotion_list.remove(emotion)
        self._refresh_points()
        return emotion

    def clear_emotions_list(self):
        self.emotion_list.clear()
        self._selected_emotion = None
        self._refresh_points()
        return self.emotion_list

    def move_emotion_to(self, emotion, new_x, new_y):
        if emotion not in self.emotion_list:
            raise ValueError("Emotion is not present in this Graph")

        emotion.x = new_x
        emotion.y = new_y
        self._refresh_points()
        return emotion

    def _refresh_points(self):
        offsets = [
            (emotion.x, emotion.y)
            if self._matches_filters(emotion)
            and (
                self._selected_emotion is None
                or emotion is self._selected_emotion
            )
            else (np.nan, np.nan)
            for emotion in self.emotion_list
        ]
        self.points.set_offsets(np.asarray(offsets, dtype=float).reshape(-1, 2))
        if self.emotion_list:
            self.points.set_sizes([emotion.size for emotion in self.emotion_list])
            self.points.set_color([emotion.color for emotion in self.emotion_list])

    def _matches_filters(self, emotion):
        for value, operator, threshold in (
            (emotion.x, self._x_filter_operator, self._x_filter_threshold),
            (emotion.y, self._y_filter_operator, self._y_filter_threshold),
        ):
            if operator == "gt" and value <= threshold:
                return False
            if operator == "lt" and value >= threshold:
                return False
        return True

    def _show_emotion(self, emotion):
        sector, level = self.find_emotion_sector_level(emotion)
        source = repr(emotion.source_data)
        if len(source) > 200:
            source = source[:197] + "..."

        self.annotation.xy = (emotion.x, emotion.y)
        statement_id = (
            f"Statement ID: {emotion.statement_id}\n"
            if emotion.statement_id is not None
            else ""
        )
        confidence = ""
        if emotion.valence_confidence is not None:
            average_confidence = (
                emotion.valence_confidence + emotion.arousal_confidence
            ) / 2
            confidence = (
                f"Confidence: valence {emotion.valence_confidence:g}, "
                f"arousal {emotion.arousal_confidence:g}, "
                f"average {average_confidence:g}\n"
            )
        self.annotation.set_text(
            f"ID: {emotion.pid}\n"
            f"{statement_id}"
            f"Sector: {sector}, Level: {level}\n"
            f"{confidence}"
            f"Source: {source}"
        )
        self.annotation.set_visible(True)
        self.fig.canvas.draw_idle()

    def _hide_annotation(self):
        if self.annotation.get_visible():
            self.annotation.set_visible(False)
            self.fig.canvas.draw_idle()

    def _on_hover(self, event):
        if event.inaxes != self.ax:
            self._hide_annotation()
            return

        hit, details = self.points.contains(event)
        indices = details.get("ind", [])
        if hit and len(indices):
            self._show_emotion(self.emotion_list[int(indices[0])])
        else:
            self._hide_annotation()

    def _on_pick(self, event):
        if event.artist is self.points and len(event.ind):
            emotion = self.emotion_list[int(event.ind[0])]
            self._selected_emotion = (
                None if emotion is self._selected_emotion else emotion
            )
            self._refresh_points()
            self.fig.canvas.draw_idle()
            self._show_emotion(emotion)

    def find_emotion_sector_level(self, emotion):
        radius = np.hypot(emotion.x, emotion.y)
        angle = np.arctan2(emotion.y, emotion.x) % (2 * np.pi)
        sector = int(angle / (2 * np.pi / 8))
        level = min(int(radius // 20), 4)
        return sector, level

    def nearest_emotions(self, emotion, n=5):
        """Return the n closest embedded emotions and their cosine similarities."""
        if emotion not in self.emotion_list:
            raise ValueError("Emotion is not present in this Graph")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        if emotion.embedding is None:
            raise ValueError("Emotion does not have an embedding")

        query = np.asarray(emotion.embedding, dtype=float).reshape(-1)
        if (
            query.size == 0
            or not np.isfinite(query).all()
            or np.linalg.norm(query) == 0
        ):
            raise ValueError("Emotion embedding must be finite and non-zero")

        candidates = []
        vectors = []
        norms = []
        for candidate in self.emotion_list:
            if candidate is emotion or candidate.embedding is None:
                continue
            vector = np.asarray(candidate.embedding, dtype=float).reshape(-1)
            if vector.shape != query.shape:
                raise ValueError("Emotion embeddings must have matching dimensions")
            norm = np.linalg.norm(vector)
            if not np.isfinite(vector).all() or norm == 0:
                raise ValueError("Emotion embeddings must be finite and non-zero")
            candidates.append(candidate)
            vectors.append(vector)
            norms.append(norm)

        if not candidates:
            return []

        similarities = (np.asarray(vectors) @ query) / (
            np.asarray(norms) * np.linalg.norm(query)
        )
        ranked = sorted(
            zip(candidates, similarities),
            key=lambda result: result[1],
            reverse=True,
        )
        return [(candidate, float(similarity)) for candidate, similarity in ranked[:n]]

    def group_emotions(self):
        groups = defaultdict(list)
        for emotion in self.emotion_list:
            groups[self.find_emotion_sector_level(emotion)].append(emotion)
        return groups

    def show(self):
        plt.show()

    def show_interactive(self):
        import ipywidgets as widgets
        from IPython.display import display

        graph_output = widgets.Output()
        with graph_output:
            display(self.fig)

        id_input = widgets.IntText(
            description="Emotion ID:",
            value=1,
            layout=widgets.Layout(width="220px"),
        )
        search_button = widgets.Button(
            description="Search",
            button_style="primary",
            icon="search",
        )
        search_status = widgets.Label()

        x_operator = widgets.Dropdown(
            options=[
                ("Any", "any"),
                ("Greater than", "gt"),
                ("Less than", "lt"),
            ],
            value=self._x_filter_operator,
            description=f"{self.x_axis_name}:",
            layout=widgets.Layout(width="220px"),
        )
        x_threshold = widgets.FloatSlider(
            min=-self.RADIUS,
            max=self.RADIUS,
            step=1,
            value=self._x_filter_threshold,
            continuous_update=False,
            readout_format=".0f",
            description="Threshold:",
        )
        y_operator = widgets.Dropdown(
            options=[
                ("Any", "any"),
                ("Greater than", "gt"),
                ("Less than", "lt"),
            ],
            value=self._y_filter_operator,
            description=f"{self.y_axis_name}:",
            layout=widgets.Layout(width="220px"),
        )
        y_threshold = widgets.FloatSlider(
            min=-self.RADIUS,
            max=self.RADIUS,
            step=1,
            value=self._y_filter_threshold,
            continuous_update=False,
            readout_format=".0f",
            description="Threshold:",
        )
        filter_status = widgets.Label()

        def apply_filters(_=None):
            self._x_filter_operator = x_operator.value
            self._x_filter_threshold = x_threshold.value
            self._y_filter_operator = y_operator.value
            self._y_filter_threshold = y_threshold.value
            self._selected_emotion = None
            self.annotation.set_visible(False)
            self._refresh_points()
            visible_count = sum(
                self._matches_filters(emotion) for emotion in self.emotion_list
            )
            filter_status.value = (
                f"Showing {visible_count} of {len(self.emotion_list)} emotions"
            )
            self.fig.canvas.draw_idle()

        def search_emotion(_):
            emotion = next(
                (
                    candidate
                    for candidate in self.emotion_list
                    if candidate.pid == id_input.value
                ),
                None,
            )
            if emotion is None:
                search_status.value = f"No emotion found with ID {id_input.value}."
                return

            x_operator.value = "any"
            y_operator.value = "any"
            self._selected_emotion = emotion
            self._refresh_points()
            self._show_emotion(emotion)
            search_status.value = f"Found emotion ID {emotion.pid}."
            self.fig.canvas.draw_idle()

        search_button.on_click(search_emotion)
        for control in (x_operator, x_threshold, y_operator, y_threshold):
            control.observe(apply_filters, names="value")

        apply_filters()
        controls = widgets.VBox(
            [
                widgets.HBox([id_input, search_button]),
                search_status,
                widgets.HBox([x_operator, x_threshold]),
                widgets.HBox([y_operator, y_threshold]),
                filter_status,
            ]
        )
        tabs = widgets.Tab(children=[graph_output, controls])
        tabs.set_title(0, "Graph")
        tabs.set_title(1, "Search & Filters")
        display(tabs)
        return tabs
