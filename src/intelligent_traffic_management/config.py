from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class SimulationConfig:
    history_limit: int = 120
    prediction_window: int = 10
    vehicle_weights: dict[str, float] = field(
        default_factory=lambda: {
            "car": 1.0,
            "motorcycle": 0.5,
            "truck": 2.5,
            "bus": 3.0,
        }
    )


@dataclass(slots=True)
class SignalTimingConfig:
    traditional_green_seconds: int = 60
    yellow_seconds: int = 3
    smart_min_green_seconds: int = 10
    smart_max_green_seconds: int = 60
    smart_base_green_seconds: int = 10
    smart_density_scale: float = 4.0


@dataclass(slots=True)
class DetectorConfig:
    min_contour_area: int = 700
    blur_kernel_size: int = 5
    incoming_split_ratio: float = 0.5
    stop_line_ratio: float = 0.48
    auto_lane_detection: bool = True
    lane_history_limit: int = 60
    lane_split_alpha: float = 0.2
    motion_tracker_iou_threshold: float = 0.15
    motion_tracker_max_age: int = 18
    motion_min_track_hits: int = 1
    lane_group_threshold_ratio: float = 0.1
    dominant_lane_min_share: float = 0.2
    direction_history_limit: int = 45
    yolo_weights_path: str = "yolo11n.pt"
    yolo_confidence_threshold: float = 0.35
    yolo_iou_threshold: float = 0.45


@dataclass(slots=True)
class PredictorConfig:
    predictor_mode: str = "moving_average"
    moving_average_window: int = 10
    pseudo_lstm_window: int = 12
    pseudo_lstm_trend_weight: float = 0.35
