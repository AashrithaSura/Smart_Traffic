from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class VehicleDetection:
    vehicle_id: int
    vehicle_type: str
    x: float
    y: float
    lane_id: int
    direction: str
    before_stop_line: bool
    width: float = 0.0
    height: float = 0.0


@dataclass(slots=True)
class TrafficRecord:
    timestamp: float
    lane1_density: float
    lane2_density: float
    vehicles_in: int
    vehicles_out: int


@dataclass(slots=True)
class SystemSnapshot:
    timestamp: float
    density_processed_total: int
    lane1_density: float
    lane2_density: float
    predicted_lane1_density: float
    predicted_lane2_density: float
    lane_split_x: float
    detected_lane_count: int
    detections_count: int
    traditional_lane: int
    traditional_signal_state: str
    traditional_lane_1_state: str
    traditional_lane_2_state: str
    traditional_remaining_green: int
    smart_lane: int
    smart_signal_state: str
    smart_lane_1_state: str
    smart_lane_2_state: str
    smart_remaining_green: int
    traditional_processed_total: int
    smart_processed_total: int


@dataclass(slots=True)
class ComparisonMetrics:
    density_processed_total: int
    traditional_total_processed: int
    smart_total_processed: int
    improvement_percentage: float
    traditional_lane_1_served: int
    traditional_lane_2_served: int
    smart_lane_1_served: int
    smart_lane_2_served: int
