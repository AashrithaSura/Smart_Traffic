from __future__ import annotations

from intelligent_traffic_management.config import PredictorConfig, SignalTimingConfig, SimulationConfig
from intelligent_traffic_management.density import calculate_all_lane_densities
from intelligent_traffic_management.history import TrafficHistoryBuffer
from intelligent_traffic_management.models import (
    ComparisonMetrics,
    SystemSnapshot,
    TrafficRecord,
    VehicleDetection,
)
from intelligent_traffic_management.predictor import build_predictor
from intelligent_traffic_management.signals import (
    IntelligentSignalController,
    TraditionalSignalController,
)


class TrafficManagementSystem:
    def __init__(
        self,
        simulation_config: SimulationConfig,
        signal_config: SignalTimingConfig,
        predictor_config: PredictorConfig,
    ) -> None:
        self.simulation_config = simulation_config
        self.signal_config = signal_config
        self.predictor = build_predictor(
            mode=predictor_config.predictor_mode,
            moving_average_window=predictor_config.moving_average_window,
            pseudo_lstm_window=predictor_config.pseudo_lstm_window,
            trend_weight=predictor_config.pseudo_lstm_trend_weight,
        )
        self.history = TrafficHistoryBuffer(limit=simulation_config.history_limit)
        self.traditional_signal = TraditionalSignalController(
            green_duration=signal_config.traditional_green_seconds,
            yellow_duration=signal_config.yellow_seconds,
        )
        self.smart_signal = IntelligentSignalController(config=signal_config)
        self.traditional_processed_total = 0
        self.smart_processed_total = 0
        self.traditional_lane_1_served = 0
        self.traditional_lane_2_served = 0
        self.smart_lane_1_served = 0
        self.smart_lane_2_served = 0
        self.snapshots: list[SystemSnapshot] = []
        self.last_timestamp: float | None = None
        self.previous_vehicle_states: dict[int, VehicleDetection] = {}
        self.traditional_counted_ids: set[int] = set()
        self.smart_counted_ids: set[int] = set()
        self.crossing_band_px: float = 60.0
        self.density_analyzed_ids: set[int] = set()

    def process_timestep(
        self,
        timestamp: float,
        detections: list[VehicleDetection],
        lane_split_x: float = 0.0,
        detected_lane_count: int = 0,
        stop_line_y: float = 0.0,
    ) -> SystemSnapshot:
        if self.last_timestamp is None:
            delta_time = 1.0
        else:
            delta_time = max(0.001, timestamp - self.last_timestamp)
        self.last_timestamp = timestamp

        lane1_density, lane2_density = calculate_all_lane_densities(
            detections=detections,
            vehicle_weights=self.simulation_config.vehicle_weights,
        )
        self.density_analyzed_ids.update(detection.vehicle_id for detection in detections)

        vehicles_in = len([d for d in detections if d.direction == "incoming"])
        vehicles_out = len([d for d in detections if d.direction == "outgoing"])

        self.history.append(
            TrafficRecord(
                timestamp=timestamp,
                lane1_density=lane1_density,
                lane2_density=lane2_density,
                vehicles_in=vehicles_in,
                vehicles_out=vehicles_out,
            )
        )

        predicted_lane1_density, predicted_lane2_density = self.predictor.predict(
            lane1_values=self.history.values_for_lane(1),
            lane2_values=self.history.values_for_lane(2),
        )

        self.traditional_signal.tick(delta_time)
        self.smart_signal.update(
            delta_time=delta_time,
            predicted_lane1_density=predicted_lane1_density,
            predicted_lane2_density=predicted_lane2_density,
        )
        traditional_served, smart_served = self._count_crossings(
            detections=detections,
            stop_line_y=stop_line_y,
        )
        self.traditional_processed_total += traditional_served
        self.smart_processed_total += smart_served
        if self.traditional_signal.active_lane == 1:
            self.traditional_lane_1_served += traditional_served
        else:
            self.traditional_lane_2_served += traditional_served
        if self.smart_signal.active_lane == 1:
            self.smart_lane_1_served += smart_served
        else:
            self.smart_lane_2_served += smart_served

        traditional_lane_states = self.traditional_signal.lane_states()
        smart_lane_states = self.smart_signal.lane_states()

        return SystemSnapshot(
            timestamp=timestamp,
            density_processed_total=len(self.density_analyzed_ids),
            lane1_density=lane1_density,
            lane2_density=lane2_density,
            predicted_lane1_density=predicted_lane1_density,
            predicted_lane2_density=predicted_lane2_density,
            lane_split_x=lane_split_x,
            detected_lane_count=detected_lane_count,
            detections_count=len(detections),
            traditional_lane=self.traditional_signal.active_lane,
            traditional_signal_state=self.traditional_signal.phase,
            traditional_lane_1_state=traditional_lane_states[1],
            traditional_lane_2_state=traditional_lane_states[2],
            traditional_remaining_green=self.traditional_signal.display_remaining_green,
            smart_lane=self.smart_signal.active_lane,
            smart_signal_state=self.smart_signal.phase,
            smart_lane_1_state=smart_lane_states[1],
            smart_lane_2_state=smart_lane_states[2],
            smart_remaining_green=self.smart_signal.display_remaining_green,
            traditional_processed_total=self.traditional_processed_total,
            smart_processed_total=self.smart_processed_total,
        )

    def _count_crossings(
        self,
        detections: list[VehicleDetection],
        stop_line_y: float,
    ) -> tuple[int, int]:
        current_vehicle_states = {detection.vehicle_id: detection for detection in detections}
        traditional_served = 0
        smart_served = 0

        for vehicle_id, current in current_vehicle_states.items():
            previous = self.previous_vehicle_states.get(vehicle_id)
            if previous is None:
                continue

            if stop_line_y <= 0:
                crossed_stop_line = previous.before_stop_line and not current.before_stop_line
            else:
                crossed_down = previous.y < stop_line_y <= current.y
                crossed_up = previous.y > stop_line_y >= current.y
                crossed_stop_line = crossed_down or crossed_up

            lane_for_count = previous.lane_id if previous.lane_id in (1, 2) else current.lane_id
            if not crossed_stop_line:
                continue

            if (
                vehicle_id not in self.traditional_counted_ids
                and self.traditional_signal.phase == "green"
                and lane_for_count == self.traditional_signal.active_lane
            ):
                traditional_served += 1
                self.traditional_counted_ids.add(vehicle_id)

            if (
                vehicle_id not in self.smart_counted_ids
                and self.smart_signal.phase == "green"
                and lane_for_count == self.smart_signal.active_lane
            ):
                smart_served += 1
                self.smart_counted_ids.add(vehicle_id)

        disappeared_ids = set(self.previous_vehicle_states) - set(current_vehicle_states)
        for vehicle_id in disappeared_ids:
            previous = self.previous_vehicle_states[vehicle_id]
            near_stop_line = stop_line_y > 0 and abs(previous.y - stop_line_y) <= self.crossing_band_px
            if not near_stop_line:
                continue

            if (
                vehicle_id not in self.traditional_counted_ids
                and self.traditional_signal.phase == "green"
                and previous.lane_id == self.traditional_signal.active_lane
            ):
                traditional_served += 1
                self.traditional_counted_ids.add(vehicle_id)

            if (
                vehicle_id not in self.smart_counted_ids
                and self.smart_signal.phase == "green"
                and previous.lane_id == self.smart_signal.active_lane
            ):
                smart_served += 1
                self.smart_counted_ids.add(vehicle_id)

        self.previous_vehicle_states = current_vehicle_states
        return traditional_served, smart_served

    def get_history_records(self) -> list[TrafficRecord]:
        return self.history.as_list()

    def build_comparison(self) -> ComparisonMetrics:
        if self.traditional_processed_total == 0:
            improvement = 0.0
        else:
            improvement = (
                (self.smart_processed_total - self.traditional_processed_total)
                / self.traditional_processed_total
            ) * 100.0

        return ComparisonMetrics(
            density_processed_total=len(self.density_analyzed_ids),
            traditional_total_processed=self.traditional_processed_total,
            smart_total_processed=self.smart_processed_total,
            improvement_percentage=improvement,
            traditional_lane_1_served=self.traditional_lane_1_served,
            traditional_lane_2_served=self.traditional_lane_2_served,
            smart_lane_1_served=self.smart_lane_1_served,
            smart_lane_2_served=self.smart_lane_2_served,
        )
