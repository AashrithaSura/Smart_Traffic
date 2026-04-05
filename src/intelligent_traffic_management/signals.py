from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from intelligent_traffic_management.config import SignalTimingConfig


@dataclass(slots=True)
class TraditionalSignalController:
    green_duration: int
    yellow_duration: int
    active_lane: int = 1
    remaining_green: float = 60.0
    phase: str = "green"
    pending_lane: int = 2

    def __post_init__(self) -> None:
        self.remaining_green = float(self.green_duration)
        self.pending_lane = 2 if self.active_lane == 1 else 1

    def tick(self, delta_time: float) -> None:
        self.remaining_green -= delta_time
        while self.remaining_green <= 0:
            if self.phase == "green":
                self.phase = "yellow"
                self.pending_lane = 2 if self.active_lane == 1 else 1
                self.remaining_green += float(self.yellow_duration)
            else:
                self.phase = "green"
                self.active_lane = self.pending_lane
                self.pending_lane = 2 if self.active_lane == 1 else 1
                self.remaining_green += float(self.green_duration)

    @property
    def display_remaining_green(self) -> int:
        return max(0, ceil(self.remaining_green))

    def lane_states(self) -> dict[int, str]:
        if self.phase == "green":
            return {
                1: "green" if self.active_lane == 1 else "red",
                2: "green" if self.active_lane == 2 else "red",
            }
        return {
            1: "yellow" if self.active_lane == 1 else "red",
            2: "yellow" if self.active_lane == 2 else "red",
        }


@dataclass(slots=True)
class IntelligentSignalController:
    config: SignalTimingConfig
    active_lane: int = 1
    remaining_green: float = 10.0
    phase: str = "green"
    pending_lane: int = 2

    def __post_init__(self) -> None:
        self.remaining_green = float(self.config.smart_min_green_seconds)
        self.pending_lane = 2 if self.active_lane == 1 else 1

    def choose_lane(self, predicted_lane1_density: float, predicted_lane2_density: float) -> int:
        if predicted_lane2_density > predicted_lane1_density:
            return 2
        return 1

    def compute_green_time(self, predicted_density: float) -> float:
        calculated = float(
            round(
                self.config.smart_base_green_seconds
                + self.config.smart_density_scale * predicted_density
            )
        )
        return float(max(
            self.config.smart_min_green_seconds,
            min(self.config.smart_max_green_seconds, calculated),
        ))

    def update(self, delta_time: float, predicted_lane1_density: float, predicted_lane2_density: float) -> None:
        self.remaining_green -= delta_time
        while self.remaining_green <= 0:
            if self.phase == "green":
                self.phase = "yellow"
                self.pending_lane = self.choose_lane(
                    predicted_lane1_density=predicted_lane1_density,
                    predicted_lane2_density=predicted_lane2_density,
                )
                self.remaining_green += float(self.config.yellow_seconds)
            else:
                self.phase = "green"
                self.active_lane = self.pending_lane
                selected_density = (
                    predicted_lane1_density if self.active_lane == 1 else predicted_lane2_density
                )
                self.remaining_green += self.compute_green_time(selected_density)

    @property
    def display_remaining_green(self) -> int:
        return max(0, ceil(self.remaining_green))

    def lane_states(self) -> dict[int, str]:
        if self.phase == "green":
            return {
                1: "green" if self.active_lane == 1 else "red",
                2: "green" if self.active_lane == 2 else "red",
            }
        return {
            1: "yellow" if self.active_lane == 1 else "red",
            2: "yellow" if self.active_lane == 2 else "red",
        }
