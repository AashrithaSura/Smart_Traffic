from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from intelligent_traffic_management.config import DetectorConfig
from intelligent_traffic_management.models import VehicleDetection
from intelligent_traffic_management.tracker import SimpleTracker

try:
    import cv2
except ImportError:  # pragma: no cover - handled at runtime
    cv2 = None

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - handled at runtime
    YOLO = None


class FrameDetector(Protocol):
    def detect(self, frame, frame_index: int) -> list[VehicleDetection]:
        """Return normalized detections for the current frame."""


class LaneAwareDetector:
    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.lane_centers: deque[float] = deque(maxlen=config.lane_history_limit)
        self.current_lane_split_x = 0.0
        self.current_detected_lane_count = 0
        self.current_lane_guides: list[float] = []

    def _classify_track(
        self,
        frame_width: int,
        frame_height: int,
        center_x: float,
        center_y: float,
    ) -> tuple[int, str, bool]:
        incoming_boundary_y = int(frame_height * self.config.incoming_split_ratio)
        stop_line_y = int(frame_height * self.config.stop_line_ratio)
        if self.current_lane_split_x == 0.0:
            self.current_lane_split_x = frame_width / 2
        lane_id = 1 if center_x < self.current_lane_split_x else 2
        direction = "incoming" if center_y < incoming_boundary_y else "outgoing"
        before_stop_line = direction == "incoming" and center_y < stop_line_y
        return lane_id, direction, before_stop_line

    def _update_lane_split(self, frame_width: int, center_points: list[float]) -> None:
        if not self.config.auto_lane_detection or not center_points:
            return
        for center_x in center_points:
            self.lane_centers.append(center_x)
        estimated_split = sum(self.lane_centers) / len(self.lane_centers)
        clamped_split = max(frame_width * 0.25, min(frame_width * 0.75, estimated_split))
        if self.current_lane_split_x == 0.0:
            self.current_lane_split_x = clamped_split
            return
        self.current_lane_split_x = (
            (1.0 - self.config.lane_split_alpha) * self.current_lane_split_x
            + self.config.lane_split_alpha * clamped_split
        )

    def _update_detected_lane_count(self, frame_width: int, center_points: list[float]) -> None:
        if not center_points:
            self.current_detected_lane_count = 0
            self.current_lane_guides = []
            return
        threshold = max(40.0, frame_width * self.config.lane_group_threshold_ratio)
        sorted_points = sorted(center_points)
        groups: list[list[float]] = [[sorted_points[0]]]
        for point in sorted_points[1:]:
            if abs(point - groups[-1][-1]) <= threshold:
                groups[-1].append(point)
            else:
                groups.append([point])
        total_points = len(center_points)
        dominant_groups = [
            group for group in sorted(groups, key=len, reverse=True)
            if len(group) / total_points >= self.config.dominant_lane_min_share
        ]
        if not dominant_groups:
            dominant_groups = sorted(groups, key=len, reverse=True)[:1]
        dominant_groups = dominant_groups[:2]
        centers = sorted(sum(group) / len(group) for group in dominant_groups)
        self.current_detected_lane_count = len(centers)
        self.current_lane_guides = centers


@dataclass(slots=True)
class DemoDetector:
    def detect(self, frame, frame_index: int) -> list[VehicleDetection]:
        lane1_load = 2 + (frame_index % 4)
        lane2_load = 1 + ((frame_index + 2) % 5)
        detections: list[VehicleDetection] = []
        vehicle_types_lane1 = ["car", "motorcycle", "truck", "car", "bus", "car"]
        vehicle_types_lane2 = ["car", "car", "motorcycle", "bus", "truck", "car"]

        for index in range(lane1_load):
            detections.append(
                VehicleDetection(
                    vehicle_id=100 + frame_index * 10 + index,
                    vehicle_type=vehicle_types_lane1[index],
                    x=120,
                    y=80 + index * 18,
                    width=40,
                    height=20,
                    lane_id=1,
                    direction="incoming",
                    before_stop_line=True,
                )
            )

        for index in range(lane2_load):
            detections.append(
                VehicleDetection(
                    vehicle_id=200 + frame_index * 10 + index,
                    vehicle_type=vehicle_types_lane2[index],
                    x=260,
                    y=90 + index * 18,
                    width=40,
                    height=20,
                    lane_id=2,
                    direction="incoming",
                    before_stop_line=True,
                )
            )

        return detections


class MotionDetector(LaneAwareDetector):
    def __init__(self, config: DetectorConfig) -> None:
        if cv2 is None:
            raise RuntimeError(
                "OpenCV is not installed. Install dependencies from requirements.txt to use motion detection."
            )
        super().__init__(config)
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200,
            varThreshold=32,
            detectShadows=False,
        )
        self.tracker = SimpleTracker(
            iou_threshold=config.motion_tracker_iou_threshold,
            max_age=config.motion_tracker_max_age,
        )

    def detect(self, frame, frame_index: int) -> list[VehicleDetection]:
        frame_height, frame_width = frame.shape[:2]
        if self.current_lane_split_x == 0.0:
            self.current_lane_split_x = frame_width / 2

        blurred = cv2.GaussianBlur(
            frame,
            (self.config.blur_kernel_size, self.config.blur_kernel_size),
            0,
        )
        mask = self.background_subtractor.apply(blurred)
        _, threshold = cv2.threshold(mask, 180, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.dilate(cleaned, kernel, iterations=2)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_detections: list[tuple[float, float, float, float, str]] = []
        contour_centers: list[float] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.config.min_contour_area:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            center_x = x + width / 2
            contour_centers.append(center_x)
            raw_detections.append((x, y, x + width, y + height, "car"))

        self._update_lane_split(frame_width, contour_centers)
        self._update_detected_lane_count(frame_width, contour_centers)
        tracks = self.tracker.update(raw_detections)
        detections: list[VehicleDetection] = []
        for track in tracks:
            if track.hits < self.config.motion_min_track_hits:
                continue
            lane_id, direction, before_stop_line = self._classify_track(
                frame_width=frame_width,
                frame_height=frame_height,
                center_x=track.center_x,
                center_y=track.center_y,
            )
            detections.append(
                VehicleDetection(
                    vehicle_id=track.track_id,
                    vehicle_type=track.label,
                    x=track.center_x,
                    y=track.center_y,
                    width=track.width,
                    height=track.height,
                    lane_id=lane_id,
                    direction=direction,
                    before_stop_line=before_stop_line,
                )
            )
        return detections


class YOLOTrackerDetector(LaneAwareDetector):
    VEHICLE_CLASS_MAP = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    def __init__(self, config: DetectorConfig) -> None:
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics YOLO is not installed. Install 'ultralytics' to use YOLO detection."
            )
        super().__init__(config)
        weights_path = Path(config.yolo_weights_path)
        self.model = YOLO(str(weights_path))
        self.tracker = SimpleTracker(iou_threshold=config.yolo_iou_threshold, max_age=10)

    def detect(self, frame, frame_index: int) -> list[VehicleDetection]:
        frame_height, frame_width = frame.shape[:2]
        if self.current_lane_split_x == 0.0:
            self.current_lane_split_x = frame_width / 2

        results = self.model(frame, verbose=False, conf=self.config.yolo_confidence_threshold)
        raw_detections: list[tuple[float, float, float, float, str]] = []
        contour_centers: list[float] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0].item())
                label = self.VEHICLE_CLASS_MAP.get(class_id)
                if label is None:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                raw_detections.append((x1, y1, x2, y2, label))
                contour_centers.append((x1 + x2) / 2)

        tracks = self.tracker.update(raw_detections)
        detections: list[VehicleDetection] = []
        for track in tracks:
            lane_id, direction, before_stop_line = self._classify_track(
                frame_width=frame_width,
                frame_height=frame_height,
                center_x=track.center_x,
                center_y=track.center_y,
            )
            detections.append(
                VehicleDetection(
                    vehicle_id=track.track_id,
                    vehicle_type=track.label,
                    x=track.center_x,
                    y=track.center_y,
                    width=track.width,
                    height=track.height,
                    lane_id=lane_id,
                    direction=direction,
                    before_stop_line=before_stop_line,
                )
            )

        self._update_lane_split(frame_width, contour_centers)
        self._update_detected_lane_count(frame_width, contour_centers)
        return detections


def build_detector(detector_name: str, config: DetectorConfig) -> FrameDetector:
    normalized = detector_name.lower()
    if normalized == "demo":
        return DemoDetector()
    if normalized == "motion":
        return MotionDetector(config=config)
    if normalized == "yolo":
        return YOLOTrackerDetector(config=config)
    raise ValueError(f"Unsupported detector: {detector_name}")
