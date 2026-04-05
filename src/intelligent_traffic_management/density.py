from __future__ import annotations

from intelligent_traffic_management.models import VehicleDetection


def filter_waiting_incoming_vehicles(
    detections: list[VehicleDetection],
) -> list[VehicleDetection]:
    return [
        detection
        for detection in detections
        if detection.direction == "incoming" and detection.before_stop_line
    ]


def calculate_lane_density(
    detections: list[VehicleDetection],
    lane_id: int,
    vehicle_weights: dict[str, float],
) -> float:
    density = 0.0
    for detection in detections:
        if detection.lane_id != lane_id:
            continue
        density += vehicle_weights.get(detection.vehicle_type, 1.0)
    return density


def calculate_all_lane_densities(
    detections: list[VehicleDetection],
    vehicle_weights: dict[str, float],
) -> tuple[float, float]:
    waiting_vehicles = filter_waiting_incoming_vehicles(detections)
    lane1_density = calculate_lane_density(waiting_vehicles, 1, vehicle_weights)
    lane2_density = calculate_lane_density(waiting_vehicles, 2, vehicle_weights)
    return lane1_density, lane2_density
