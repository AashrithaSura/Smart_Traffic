from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class TrafficPredictor(Protocol):
    def predict(self, lane1_values: list[float], lane2_values: list[float]) -> tuple[float, float]:
        """Return predicted densities for lane 1 and lane 2."""


@dataclass(slots=True)
class MovingAveragePredictor:
    window: int = 10

    def predict(self, lane1_values: list[float], lane2_values: list[float]) -> tuple[float, float]:
        return (
            moving_average_prediction(lane1_values, self.window),
            moving_average_prediction(lane2_values, self.window),
        )


@dataclass(slots=True)
class PseudoLSTMPredictor:
    window: int = 12
    trend_weight: float = 0.35

    def predict(self, lane1_values: list[float], lane2_values: list[float]) -> tuple[float, float]:
        return (
            pseudo_lstm_prediction(lane1_values, self.window, self.trend_weight),
            pseudo_lstm_prediction(lane2_values, self.window, self.trend_weight),
        )


def moving_average_prediction(values: list[float], window: int) -> float:
    if not values:
        return 0.0
    relevant = values[-window:]
    return sum(relevant) / len(relevant)


def pseudo_lstm_prediction(values: list[float], window: int, trend_weight: float) -> float:
    """A lightweight LSTM placeholder using recent average plus trend extrapolation."""
    if not values:
        return 0.0
    relevant = values[-window:]
    baseline = sum(relevant) / len(relevant)
    if len(relevant) < 2:
        return baseline
    trend = relevant[-1] - relevant[0]
    adjusted = baseline + trend_weight * trend
    return max(0.0, adjusted)


def build_predictor(mode: str, moving_average_window: int, pseudo_lstm_window: int, trend_weight: float) -> TrafficPredictor:
    normalized = mode.lower()
    if normalized == "moving_average":
        return MovingAveragePredictor(window=moving_average_window)
    if normalized == "pseudo_lstm":
        return PseudoLSTMPredictor(window=pseudo_lstm_window, trend_weight=trend_weight)
    raise ValueError(f"Unsupported predictor mode: {mode}")
