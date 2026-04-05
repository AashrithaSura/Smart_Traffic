from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
import random

from intelligent_traffic_management.config import PredictorConfig, SignalTimingConfig
from intelligent_traffic_management.predictor import moving_average_prediction, pseudo_lstm_prediction

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


APPROACHES = ("west", "north", "east", "south")
ASSET_FOLDERS = {
    "west": "right",
    "north": "down",
    "east": "left",
    "south": "up",
}
VEHICLE_TYPES = ("car", "bus", "truck", "bike")
VEHICLE_SPEEDS = {
    "car": 2.25,
    "bus": 1.8,
    "truck": 1.8,
    "bike": 2.5,
}
LANE_STARTS = {
    "west": [(0.0, 348.0), (0.0, 370.0), (0.0, 398.0)],
    "north": [(755.0, 0.0), (727.0, 0.0), (697.0, 0.0)],
    "east": [(1400.0, 498.0), (1400.0, 466.0), (1400.0, 436.0)],
    "south": [(602.0, 800.0), (627.0, 800.0), (657.0, 800.0)],
}
STOP_LINES = {
    "west": 590.0,
    "north": 330.0,
    "east": 800.0,
    "south": 535.0,
}
DEFAULT_STOPS = {
    "west": 580.0,
    "north": 320.0,
    "east": 810.0,
    "south": 545.0,
}
GAP = 15.0
SPAWN_INTERVAL_SECONDS = 2.2
MOVEMENT_SCALE = 6.0
MAX_WAITING_PER_APPROACH = 10


@dataclass(slots=True)
class SimulationSignalState:
    state: str
    label: str


@dataclass(slots=True)
class SimulationSnapshot:
    timestamp: float
    traditional_signals: dict[str, SimulationSignalState]
    smart_signals: dict[str, SimulationSignalState]
    traditional_queues: dict[str, int]
    smart_queues: dict[str, int]
    traditional_processed: int
    smart_processed: int
    predicted_density: dict[str, float]
    traditional_vehicles: list[tuple[str, float, float, str]]
    smart_vehicles: list[tuple[str, float, float, str]]


@dataclass(slots=True)
class SimVehicle:
    approach: str
    lane: int
    vehicle_class: str
    x: float
    y: float
    speed: float
    width: int
    height: int
    stop: float
    crossed: bool = False

    def key(self) -> tuple[str, float, float, str]:
        return (self.approach, self.x, self.y, self.vehicle_class)


@dataclass(slots=True)
class ControllerState:
    current_green: int = 0
    next_green: int = 1
    phase_state: str = "green"
    remaining: float = 20.0
    vehicles: list[SimVehicle] = field(default_factory=list)
    crossed_counts: dict[str, int] = field(default_factory=lambda: {name: 0 for name in APPROACHES})


@dataclass(slots=True)
class FourWayIntersectionSimulation:
    signal_config: SignalTimingConfig
    predictor_config: PredictorConfig
    traditional: ControllerState = field(init=False)
    smart: ControllerState = field(init=False)
    random: random.Random = field(init=False)
    timestamp: float = 0.0
    spawn_carry: float = 0.0
    predicted_history: dict[str, list[float]] = field(default_factory=lambda: {name: [] for name in APPROACHES})
    sprite_sizes: dict[tuple[str, str], tuple[int, int]] = field(init=False)

    def __post_init__(self) -> None:
        self.random = random.Random(7)
        self.traditional = ControllerState(
            remaining=float(self.signal_config.traditional_green_seconds),
        )
        self.smart = ControllerState(
            remaining=float(self.signal_config.smart_min_green_seconds),
        )
        self.sprite_sizes = self._load_sprite_sizes()

    @property
    def traditional_processed(self) -> int:
        return sum(self.traditional.crossed_counts.values())

    @property
    def smart_processed(self) -> int:
        return sum(self.smart.crossed_counts.values())

    def step(self, delta_time: float = 1.0) -> SimulationSnapshot:
        self.timestamp += delta_time
        self._spawn_vehicles(delta_time)

        predicted_density = {}
        for approach in APPROACHES:
            waiting = self._waiting_count(self.smart.vehicles, approach)
            history = self.predicted_history[approach]
            history.append(float(waiting))
            if len(history) > 120:
                del history[:-120]
            predicted_density[approach] = self._predict(history)

        self._tick_traditional(delta_time)
        self._tick_smart(delta_time, predicted_density)

        self._move_controller(self.traditional)
        self._move_controller(self.smart)

        return SimulationSnapshot(
            timestamp=self.timestamp,
            traditional_signals=self._build_signal_display(self.traditional, show_red_countdown=True),
            smart_signals=self._build_signal_display(self.smart, show_red_countdown=False),
            traditional_queues=self._queue_counts(self.traditional.vehicles),
            smart_queues=self._queue_counts(self.smart.vehicles),
            traditional_processed=self.traditional_processed,
            smart_processed=self.smart_processed,
            predicted_density=predicted_density,
            traditional_vehicles=[vehicle.key() for vehicle in self.traditional.vehicles],
            smart_vehicles=[vehicle.key() for vehicle in self.smart.vehicles],
        )

    def _spawn_vehicles(self, delta_time: float) -> None:
        self.spawn_carry += delta_time
        while self.spawn_carry >= SPAWN_INTERVAL_SECONDS:
            self.spawn_carry -= SPAWN_INTERVAL_SECONDS
            approach = self.random.choices(APPROACHES, weights=[4, 4, 3, 3], k=1)[0]
            if self._waiting_count(self.smart.vehicles, approach) >= MAX_WAITING_PER_APPROACH:
                continue
            vehicle_class = self.random.choices(VEHICLE_TYPES, weights=[8, 1, 1, 1], k=1)[0]
            lane = 0 if vehicle_class == "bike" else self.random.randint(1, 2)
            vehicle = self._create_vehicle(approach, lane, vehicle_class)
            twin = self._create_vehicle(approach, lane, vehicle_class)
            self.traditional.vehicles.append(vehicle)
            self.smart.vehicles.append(twin)

    def _create_vehicle(self, approach: str, lane: int, vehicle_class: str) -> SimVehicle:
        x, y = LANE_STARTS[approach][lane]
        width, height = self.sprite_sizes.get((approach, vehicle_class), (28, 16))
        stop = self._compute_stop(approach, lane)
        return SimVehicle(
            approach=approach,
            lane=lane,
            vehicle_class=vehicle_class,
            x=x,
            y=y,
            speed=VEHICLE_SPEEDS[vehicle_class],
            width=width,
            height=height,
            stop=stop,
        )

    def _compute_stop(self, approach: str, lane: int) -> float:
        return DEFAULT_STOPS[approach]

    def _waiting_count(self, vehicles: list[SimVehicle], approach: str) -> int:
        return sum(1 for vehicle in vehicles if vehicle.approach == approach and not vehicle.crossed)

    def _predict(self, history: list[float]) -> float:
        if self.predictor_config.predictor_mode == "pseudo_lstm":
            return pseudo_lstm_prediction(
                history,
                self.predictor_config.pseudo_lstm_window,
                self.predictor_config.pseudo_lstm_trend_weight,
            )
        return moving_average_prediction(history, self.predictor_config.moving_average_window)

    def _tick_traditional(self, delta_time: float) -> None:
        self.traditional.remaining -= delta_time
        while self.traditional.remaining <= 0:
            if self.traditional.phase_state == "green":
                self.traditional.phase_state = "yellow"
                self.traditional.remaining += float(self.signal_config.yellow_seconds)
            else:
                self.traditional.phase_state = "green"
                self.traditional.current_green = self.traditional.next_green
                self.traditional.next_green = (self.traditional.current_green + 1) % len(APPROACHES)
                self.traditional.remaining += float(self.signal_config.traditional_green_seconds)

    def _tick_smart(self, delta_time: float, predicted_density: dict[str, float]) -> None:
        self.smart.remaining -= delta_time
        while self.smart.remaining <= 0:
            if self.smart.phase_state == "green":
                self.smart.phase_state = "yellow"
                self.smart.next_green = self._choose_next_approach(predicted_density)
                self.smart.remaining += float(self.signal_config.yellow_seconds)
            else:
                self.smart.phase_state = "green"
                self.smart.current_green = self.smart.next_green
                self.smart.remaining += self._adaptive_green_time(predicted_density[APPROACHES[self.smart.current_green]])

    def _choose_next_approach(self, predicted_density: dict[str, float]) -> int:
        best_name = max(APPROACHES, key=lambda name: (predicted_density[name], -APPROACHES.index(name)))
        return APPROACHES.index(best_name)

    def _adaptive_green_time(self, predicted_density: float) -> float:
        raw = round(self.signal_config.smart_base_green_seconds + self.signal_config.smart_density_scale * predicted_density)
        return float(max(self.signal_config.smart_min_green_seconds, min(self.signal_config.smart_max_green_seconds, raw)))

    def _move_controller(self, controller: ControllerState) -> None:
        lane_groups: dict[tuple[str, int], list[SimVehicle]] = {}
        for vehicle in controller.vehicles:
            lane_groups.setdefault((vehicle.approach, vehicle.lane), []).append(vehicle)

        for (approach, lane), lane_vehicles in lane_groups.items():
            lane_vehicles.sort(key=lambda item: self._sort_key(item))
            previous: SimVehicle | None = None
            for vehicle in lane_vehicles:
                self._move_vehicle(vehicle, previous, controller)
                previous = vehicle

        controller.vehicles = [vehicle for vehicle in controller.vehicles if not self._is_offscreen(vehicle)]

    def _sort_key(self, vehicle: SimVehicle) -> float:
        if vehicle.approach == "west":
            return -vehicle.x
        if vehicle.approach == "east":
            return vehicle.x
        if vehicle.approach == "north":
            return -vehicle.y
        return vehicle.y

    def _move_vehicle(self, vehicle: SimVehicle, previous: SimVehicle | None, controller: ControllerState) -> None:
        is_green = controller.phase_state == "green" and APPROACHES[controller.current_green] == vehicle.approach
        can_move = vehicle.crossed or is_green

        if not vehicle.crossed and self._crossed_stop_line(vehicle):
            vehicle.crossed = True
            controller.crossed_counts[vehicle.approach] += 1

        if not can_move and self._reached_stop(vehicle):
            return
        if previous is not None and not self._has_gap(vehicle, previous):
            return

        if vehicle.approach == "west":
            vehicle.x += vehicle.speed * MOVEMENT_SCALE
        elif vehicle.approach == "east":
            vehicle.x -= vehicle.speed * MOVEMENT_SCALE
        elif vehicle.approach == "north":
            vehicle.y += vehicle.speed * MOVEMENT_SCALE
        else:
            vehicle.y -= vehicle.speed * MOVEMENT_SCALE

        if not vehicle.crossed and self._crossed_stop_line(vehicle):
            vehicle.crossed = True
            controller.crossed_counts[vehicle.approach] += 1

    def _reached_stop(self, vehicle: SimVehicle) -> bool:
        if vehicle.approach == "west":
            return vehicle.x + vehicle.width >= vehicle.stop
        if vehicle.approach == "east":
            return vehicle.x <= vehicle.stop
        if vehicle.approach == "north":
            return vehicle.y + vehicle.height >= vehicle.stop
        return vehicle.y <= vehicle.stop

    def _crossed_stop_line(self, vehicle: SimVehicle) -> bool:
        if vehicle.approach == "west":
            return vehicle.x + vehicle.width > STOP_LINES[vehicle.approach]
        if vehicle.approach == "east":
            return vehicle.x < STOP_LINES[vehicle.approach]
        if vehicle.approach == "north":
            return vehicle.y + vehicle.height > STOP_LINES[vehicle.approach]
        return vehicle.y < STOP_LINES[vehicle.approach]

    def _has_gap(self, vehicle: SimVehicle, previous: SimVehicle) -> bool:
        if vehicle.approach == "west":
            return vehicle.x + vehicle.width < previous.x - GAP
        if vehicle.approach == "east":
            return vehicle.x > previous.x + previous.width + GAP
        if vehicle.approach == "north":
            return vehicle.y + vehicle.height < previous.y - GAP
        return vehicle.y > previous.y + previous.height + GAP

    def _is_offscreen(self, vehicle: SimVehicle) -> bool:
        return (
            vehicle.x > 1450
            or vehicle.x < -100
            or vehicle.y > 860
            or vehicle.y < -100
        )

    def _queue_counts(self, vehicles: list[SimVehicle]) -> dict[str, int]:
        return {approach: self._waiting_count(vehicles, approach) for approach in APPROACHES}

    def _build_signal_display(self, controller: ControllerState, show_red_countdown: bool) -> dict[str, SimulationSignalState]:
        display: dict[str, SimulationSignalState] = {}
        active_name = APPROACHES[controller.current_green]
        for index, approach in enumerate(APPROACHES):
            if approach == active_name:
                if controller.phase_state == "yellow":
                    display[approach] = SimulationSignalState("yellow", str(max(0, ceil(controller.remaining))))
                else:
                    display[approach] = SimulationSignalState("green", str(max(0, ceil(controller.remaining))))
            else:
                label = "---"
                if show_red_countdown and index == controller.next_green:
                    countdown = controller.remaining + (self.signal_config.yellow_seconds if controller.phase_state == "green" else 0)
                    label = str(max(0, ceil(countdown))) if countdown <= 10 else "---"
                display[approach] = SimulationSignalState("red", label)
        return display

    def _load_sprite_sizes(self) -> dict[tuple[str, str], tuple[int, int]]:
        if cv2 is None:
            return {}
        root = Path(__file__).resolve().parents[2] / "reference_repo" / "Code" / "YOLO" / "darkflow" / "images"
        sizes: dict[tuple[str, str], tuple[int, int]] = {}
        for approach, folder in ASSET_FOLDERS.items():
            for vehicle_class in VEHICLE_TYPES:
                path = root / folder / f"{vehicle_class}.png"
                if not path.exists():
                    continue
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is not None:
                    sizes[(approach, vehicle_class)] = (image.shape[1], image.shape[0])
        return sizes


class FourWaySimulationRenderer:
    def __init__(self, window_name: str = "4-Way Intersection Simulation") -> None:
        self.window_name = window_name
        self._window_initialized = False
        self.scale = 1.0
        self.frame_delay_ms = 120
        self.project_root = Path(__file__).resolve().parents[2]
        self.assets_root = self.project_root / "reference_repo" / "Code" / "YOLO" / "darkflow" / "images"
        self.background = self._load_background()
        self.signal_assets = {
            "red": self._load_rgba(self.assets_root / "signals" / "red.png"),
            "yellow": self._load_rgba(self.assets_root / "signals" / "yellow.png"),
            "green": self._load_rgba(self.assets_root / "signals" / "green.png"),
        }
        self.vehicle_assets = self._load_vehicle_assets()
        self.signal_coords = {
            "west": (530, 230),
            "north": (810, 230),
            "east": (810, 570),
            "south": (530, 570),
        }
        self.timer_coords = {
            "west": (530, 210),
            "north": (810, 210),
            "east": (810, 550),
            "south": (530, 550),
        }
        self.count_coords = {
            "west": (480, 210),
            "north": (880, 210),
            "east": (880, 550),
            "south": (480, 550),
        }

    def draw(self, snapshot: SimulationSnapshot):
        if cv2 is None:
            raise RuntimeError("OpenCV is not installed.")
        left = self._draw_panel("Traditional Signal", snapshot, False)
        right = self._draw_panel("AI Predictive Signal", snapshot, True)
        return cv2.hconcat([left, right])

    def show(self, canvas) -> int:
        if cv2 is None:
            raise RuntimeError("OpenCV is not installed.")
        if not self._window_initialized:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            self._window_initialized = True
        cv2.imshow(self.window_name, canvas)
        return cv2.waitKey(self.frame_delay_ms) & 0xFF

    def close(self) -> None:
        if cv2 is not None:
            cv2.destroyAllWindows()
        self._window_initialized = False

    def _draw_panel(self, title: str, snapshot: SimulationSnapshot, use_smart: bool):
        if cv2 is None:
            raise RuntimeError("OpenCV is not installed.")
        import numpy as np

        width = int(self.background.shape[1] * self.scale) if self.background is not None else int(1400 * self.scale)
        height = int(self.background.shape[0] * self.scale) if self.background is not None else int(800 * self.scale)
        panel = np.zeros((height + 140, width, 3), dtype=np.uint8)
        panel[:] = (18, 18, 18)
        cv2.rectangle(panel, (0, 0), (width, 42), (28, 28, 28), -1)
        cv2.putText(panel, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)

        frame = self._background_frame(width, height)
        signals = snapshot.smart_signals if use_smart else snapshot.traditional_signals
        queues = snapshot.smart_queues if use_smart else snapshot.traditional_queues
        vehicles = snapshot.smart_vehicles if use_smart else snapshot.traditional_vehicles
        processed = snapshot.smart_processed if use_smart else snapshot.traditional_processed

        for approach in APPROACHES:
            self._draw_signal(frame, approach, signals[approach])
            self._draw_count(frame, approach, queues[approach])

        for approach, x, y, vehicle_class in vehicles:
            sprite = self.vehicle_assets.get((approach, vehicle_class))
            if sprite is not None:
                self._overlay_rgba(frame, sprite, *self._scaled_point((x, y)))

        panel[42 : 42 + height, :width] = frame
        self._draw_footer(panel, snapshot, use_smart, processed)
        return panel

    def _draw_signal(self, frame, approach: str, state: SimulationSignalState) -> None:
        sprite = self.signal_assets.get(state.state)
        if sprite is not None:
            self._overlay_rgba(frame, sprite, *self._scaled_point(self.signal_coords[approach]))
        color = (0, 255, 0) if state.state == "green" else (0, 255, 255) if state.state == "yellow" else (255, 255, 255)
        cv2.putText(frame, state.label, self._scaled_point(self.timer_coords[approach]), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
        state_text = "GO" if state.state == "green" else "WAIT" if state.state == "yellow" else "STOP"
        sx, sy = self._scaled_point(self.signal_coords[approach])
        cv2.putText(frame, state_text, (sx - 10, sy + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)

    def _draw_count(self, frame, approach: str, value: int) -> None:
        cv2.putText(frame, str(value), self._scaled_point(self.count_coords[approach]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_footer(self, panel, snapshot: SimulationSnapshot, use_smart: bool, processed: int) -> None:
        y0 = panel.shape[0] - 98
        cv2.rectangle(panel, (0, y0), (panel.shape[1], panel.shape[0]), (16, 16, 16), -1)
        lines = [
            f"Time Elapsed: {snapshot.timestamp:.0f}s",
            f"Processed: {processed}",
            "Predicted | W={:.1f} N={:.1f} E={:.1f} S={:.1f}".format(
                snapshot.predicted_density["west"],
                snapshot.predicted_density["north"],
                snapshot.predicted_density["east"],
                snapshot.predicted_density["south"],
            ),
        ]
        if use_smart:
            lines.append("Adaptive controller selects the next signal from predicted demand.")
        else:
            lines.append("Traditional controller cycles through four signals with fixed timing.")
        y = y0 + 22
        for line in lines:
            cv2.putText(panel, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
            y += 23

    def _background_frame(self, width: int, height: int):
        if cv2 is None:
            raise RuntimeError("OpenCV is not installed.")
        import numpy as np

        if self.background is None:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (40, 70, 40)
            return frame
        return cv2.resize(self.background, (width, height), interpolation=cv2.INTER_AREA)

    def _load_background(self):
        if cv2 is None:
            return None
        path = self.assets_root / "mod_int.png"
        if not path.exists():
            return None
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return None
        if image.shape[0] > 800:
            image = image[:800, :, :]
        return image

    def _load_vehicle_assets(self) -> dict[tuple[str, str], object]:
        assets: dict[tuple[str, str], object] = {}
        for approach, folder in ASSET_FOLDERS.items():
            for vehicle_class in VEHICLE_TYPES:
                asset = self._load_rgba(self.assets_root / folder / f"{vehicle_class}.png")
                if asset is not None:
                    assets[(approach, vehicle_class)] = asset
        return assets

    def _load_rgba(self, path: Path):
        if cv2 is None or not path.exists():
            return None
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            return None
        return cv2.resize(
            image,
            (max(8, int(image.shape[1] * self.scale)), max(8, int(image.shape[0] * self.scale))),
            interpolation=cv2.INTER_AREA,
        )

    def _scaled_point(self, point: tuple[float, float]) -> tuple[int, int]:
        return (int(point[0] * self.scale), int(point[1] * self.scale))

    def _overlay_rgba(self, background, foreground, x: int, y: int) -> None:
        if foreground is None:
            return
        h, w = foreground.shape[:2]
        if x >= background.shape[1] or y >= background.shape[0] or x + w <= 0 or y + h <= 0:
            return

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(background.shape[1], x + w)
        y2 = min(background.shape[0], y + h)
        fx1 = x1 - x
        fy1 = y1 - y
        fx2 = fx1 + (x2 - x1)
        fy2 = fy1 + (y2 - y1)
        foreground_region = foreground[fy1:fy2, fx1:fx2]
        if foreground_region.shape[2] < 4:
            background[y1:y2, x1:x2] = foreground_region[:, :, :3]
            return

        alpha = foreground_region[:, :, 3:4] / 255.0
        background_region = background[y1:y2, x1:x2].astype("float32")
        foreground_rgb = foreground_region[:, :, :3].astype("float32")
        blended = foreground_rgb * alpha + background_region * (1.0 - alpha)
        background[y1:y2, x1:x2] = blended.astype("uint8")


def run_four_way_simulation(
    signal_config: SignalTimingConfig,
    predictor_config: PredictorConfig,
    show: bool = True,
    max_steps: int | None = None,
) -> None:
    simulation = FourWayIntersectionSimulation(signal_config=signal_config, predictor_config=predictor_config)
    renderer = FourWaySimulationRenderer() if show else None

    step = 0
    last_snapshot: SimulationSnapshot | None = None
    try:
        while True:
            if max_steps is not None and step >= max_steps:
                break
            step += 1
            delta_time = 0.35 if renderer is not None else 1.0
            last_snapshot = simulation.step(delta_time=delta_time)
            if renderer is not None:
                canvas = renderer.draw(last_snapshot)
                key = renderer.show(canvas)
                if key == ord("q"):
                    break
            else:
                print(
                    "Step {:03d} | Trad={} | AI={} | Queues W={} N={} E={} S={}".format(
                        step,
                        last_snapshot.traditional_signals[APPROACHES[simulation.traditional.current_green]].label,
                        last_snapshot.smart_signals[APPROACHES[simulation.smart.current_green]].label,
                        last_snapshot.smart_queues["west"],
                        last_snapshot.smart_queues["north"],
                        last_snapshot.smart_queues["east"],
                        last_snapshot.smart_queues["south"],
                    )
                )
    finally:
        if renderer is not None:
            renderer.close()

    print("4-way simulation summary")
    print(f"  Traditional processed: {simulation.traditional_processed}")
    print(f"  AI processed: {simulation.smart_processed}")
    improvement = 0.0
    if simulation.traditional_processed > 0:
        improvement = ((simulation.smart_processed - simulation.traditional_processed) / simulation.traditional_processed) * 100.0
    print(f"  Improvement: {improvement:.2f}%")
    if last_snapshot is not None:
        print(
            "  Final queues: W={} N={} E={} S={}".format(
                last_snapshot.smart_queues["west"],
                last_snapshot.smart_queues["north"],
                last_snapshot.smart_queues["east"],
                last_snapshot.smart_queues["south"],
            )
        )
