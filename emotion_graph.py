"""Emotion points and the Circumplex-style graph used to visualize them."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


class Emotion:
    def __init__(self, x=0, y=0, color="", size=50, source_data=None):
        self.x = x
        self.y = y
        self.color = color
        self.size = size
        self.source_data = source_data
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
        self.annotation.set_text(
            f"ID: {emotion.pid}\n"
            f"Sector: {sector}, Level: {level}\n"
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

    def nearest_emotions():
        pass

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
