from __future__ import annotations

import csv
from pathlib import Path

from intelligent_traffic_management.config import DetectorConfig, PredictorConfig, SignalTimingConfig
from intelligent_traffic_management.models import ComparisonMetrics, SystemSnapshot, TrafficRecord


def ensure_parent_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def export_history_csv(
    output_path: Path,
    records: list[TrafficRecord],
    snapshots: list[SystemSnapshot],
) -> None:
    ensure_parent_directory(output_path)
    snapshot_by_time = {snapshot.timestamp: snapshot for snapshot in snapshots}
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timestamp",
                "density_processed_total",
                "lane1_density",
                "lane2_density",
                "vehicles_in",
                "vehicles_out",
                "predicted_lane1_density",
                "predicted_lane2_density",
                "lane_split_x",
                "detected_lane_count",
                "detections_count",
                "traditional_lane",
                "traditional_signal_state",
                "traditional_lane_1_state",
                "traditional_lane_2_state",
                "traditional_remaining_green",
                "smart_lane",
                "smart_signal_state",
                "smart_lane_1_state",
                "smart_lane_2_state",
                "smart_remaining_green",
                "traditional_processed_total",
                "smart_processed_total",
            ]
        )
        for record in records:
            snapshot = snapshot_by_time.get(record.timestamp)
            if snapshot is None:
                continue
            writer.writerow(
                [
                    record.timestamp,
                    snapshot.density_processed_total,
                    record.lane1_density,
                    record.lane2_density,
                    record.vehicles_in,
                    record.vehicles_out,
                    snapshot.predicted_lane1_density,
                    snapshot.predicted_lane2_density,
                    snapshot.lane_split_x,
                    snapshot.detected_lane_count,
                    snapshot.detections_count,
                    snapshot.traditional_lane,
                    snapshot.traditional_signal_state,
                    snapshot.traditional_lane_1_state,
                    snapshot.traditional_lane_2_state,
                    snapshot.traditional_remaining_green,
                    snapshot.smart_lane,
                    snapshot.smart_signal_state,
                    snapshot.smart_lane_1_state,
                    snapshot.smart_lane_2_state,
                    snapshot.smart_remaining_green,
                    snapshot.traditional_processed_total,
                    snapshot.smart_processed_total,
                ]
            )


def export_summary_csv(
    output_path: Path,
    comparison: ComparisonMetrics,
    detector_name: str,
    predictor_name: str,
    signal_config: SignalTimingConfig,
    detector_config: DetectorConfig,
    predictor_config: PredictorConfig,
    video_name: str | None,
) -> None:
    ensure_parent_directory(output_path)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        rows = [
            ("video_name", video_name or "demo"),
            ("detector", detector_name),
            ("predictor", predictor_name),
            ("density_processed_total", comparison.density_processed_total),
            ("traditional_total_processed", comparison.traditional_total_processed),
            ("smart_total_processed", comparison.smart_total_processed),
            ("improvement_percentage", f"{comparison.improvement_percentage:.2f}"),
            ("traditional_lane_1_served", comparison.traditional_lane_1_served),
            ("traditional_lane_2_served", comparison.traditional_lane_2_served),
            ("smart_lane_1_served", comparison.smart_lane_1_served),
            ("smart_lane_2_served", comparison.smart_lane_2_served),
            ("traditional_green_seconds", signal_config.traditional_green_seconds),
            ("yellow_seconds", signal_config.yellow_seconds),
            ("smart_min_green_seconds", signal_config.smart_min_green_seconds),
            ("smart_max_green_seconds", signal_config.smart_max_green_seconds),
            ("smart_base_green_seconds", signal_config.smart_base_green_seconds),
            ("smart_density_scale", signal_config.smart_density_scale),
            ("incoming_split_ratio", detector_config.incoming_split_ratio),
            ("stop_line_ratio", detector_config.stop_line_ratio),
            ("auto_lane_detection", detector_config.auto_lane_detection),
            ("motion_tracker_iou_threshold", detector_config.motion_tracker_iou_threshold),
            ("motion_tracker_max_age", detector_config.motion_tracker_max_age),
            ("motion_min_track_hits", detector_config.motion_min_track_hits),
            ("min_contour_area", detector_config.min_contour_area),
            ("predictor_mode", predictor_config.predictor_mode),
            ("moving_average_window", predictor_config.moving_average_window),
            ("pseudo_lstm_window", predictor_config.pseudo_lstm_window),
            ("pseudo_lstm_trend_weight", predictor_config.pseudo_lstm_trend_weight),
        ]
        writer.writerows(rows)
