from __future__ import annotations

from dataclasses import dataclass

from intelligent_traffic_management.config import DetectorConfig
from intelligent_traffic_management.models import ComparisonMetrics, SystemSnapshot, VehicleDetection

try:
    import cv2
except ImportError:  # pragma: no cover - handled at runtime
    cv2 = None


@dataclass(slots=True)
class DashboardRenderer:
    detector_config: DetectorConfig
    window_name: str = "Intelligent Traffic Management"
    max_window_width: int = 1500
    max_window_height: int = 900
    fill_window: bool = False
    _window_initialized: bool = False

    def ensure_available(self) -> None:
        if cv2 is None:
            raise RuntimeError("OpenCV is not installed. Install dependencies from requirements.txt to show the dashboard.")

    def draw(
        self,
        frame,
        detections: list[VehicleDetection],
        snapshot: SystemSnapshot,
        comparison: ComparisonMetrics,
        lane_guides: list[float] | None = None,
    ):
        self.ensure_available()
        frame_height, frame_width = frame.shape[:2]
        traditional_view = self._build_signal_view(
            frame=frame,
            detections=detections,
            snapshot=snapshot,
            title="Traditional Signal",
            active_lane=snapshot.traditional_lane,
            signal_state=snapshot.traditional_signal_state,
            timer_seconds=snapshot.traditional_remaining_green,
            processed_total=comparison.traditional_total_processed,
            is_intelligent=False,
            lane_guides=lane_guides or [],
        )
        smart_view = self._build_signal_view(
            frame=frame,
            detections=detections,
            snapshot=snapshot,
            title="AI Predictive Signal",
            active_lane=snapshot.smart_lane,
            signal_state=snapshot.smart_signal_state,
            timer_seconds=snapshot.smart_remaining_green,
            processed_total=comparison.smart_total_processed,
            is_intelligent=True,
            lane_guides=lane_guides or [],
        )
        top_row = cv2.hconcat([traditional_view, smart_view])
        bottom_panel = self._build_status_panel(
            width=top_row.shape[1],
            comparison=comparison,
            snapshot=snapshot,
        )
        canvas = cv2.vconcat([top_row, bottom_panel])
        return self._resize_to_fit(canvas)

    def show(self, canvas) -> int:
        self.ensure_available()
        if not self._window_initialized:
            flags = cv2.WINDOW_NORMAL
            if not self.fill_window:
                flags |= cv2.WINDOW_KEEPRATIO
            cv2.namedWindow(self.window_name, flags)
            self._window_initialized = True
        if not self.fill_window:
            cv2.resizeWindow(self.window_name, canvas.shape[1], canvas.shape[0])
        cv2.imshow(self.window_name, canvas)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        if cv2 is not None:
            cv2.destroyAllWindows()
        self._window_initialized = False

    def _build_signal_view(
        self,
        frame,
        detections: list[VehicleDetection],
        snapshot: SystemSnapshot,
        title: str,
        active_lane: int,
        signal_state: str,
        timer_seconds: int,
        processed_total: int,
        is_intelligent: bool,
        lane_guides: list[float],
    ):
        annotated = frame.copy()
        frame_height, frame_width = annotated.shape[:2]
        lane_split_x = int(snapshot.lane_split_x or frame_width / 2)
        incoming_boundary_y = int(frame_height * self.detector_config.incoming_split_ratio)
        stop_line_y = int(frame_height * self.detector_config.stop_line_ratio)

        self._shade_lane(annotated, 0, lane_split_x, frame_height, active_lane == 1, signal_state)
        self._shade_lane(annotated, lane_split_x, frame_width, frame_height, active_lane == 2, signal_state)
        cv2.line(annotated, (lane_split_x, 0), (lane_split_x, frame_height), (0, 215, 255), 1)
        for guide_index, lane_x in enumerate(lane_guides, start=1):
            lane_x_int = int(lane_x)
            cv2.line(annotated, (lane_x_int, 62), (lane_x_int, frame_height), (0, 255, 255), 1)
            cv2.putText(
                annotated,
                f"L{guide_index}",
                (lane_x_int + 4, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.line(annotated, (0, incoming_boundary_y), (frame_width, incoming_boundary_y), (120, 120, 120), 1)
        cv2.line(annotated, (0, stop_line_y), (frame_width, stop_line_y), (0, 0, 255), 1)

        for detection in detections:
            x1 = int(detection.x - detection.width / 2)
            y1 = int(detection.y - detection.height / 2)
            x2 = int(detection.x + detection.width / 2)
            y2 = int(detection.y + detection.height / 2)
            if x2 <= x1 or y2 <= y1:
                continue
            color = (0, 255, 0) if detection.before_stop_line else (255, 160, 0)
            if detection.direction == "outgoing":
                color = (255, 0, 0)
            thickness = 2 if detection.lane_id == active_lane and detection.before_stop_line else 1
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            label = f"{detection.vehicle_type} #{detection.vehicle_id}"
            cv2.putText(annotated, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        banner_color = (22, 22, 22)
        accent_color = (130, 255, 130) if is_intelligent else (245, 245, 245)
        cv2.rectangle(annotated, (0, 0), (frame_width, 64), banner_color, -1)
        cv2.rectangle(annotated, (8, 28), (frame_width - 8, 58), (10, 10, 10), -1)
        cv2.putText(annotated, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        mode_label = signal_state.upper()
        cv2.putText(
            annotated,
            f"Lane: {active_lane}    State: {mode_label}    Timer: {timer_seconds}s    Processed: {processed_total}",
            (16, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            accent_color,
            2,
            cv2.LINE_AA,
        )
        self._draw_lane_status_boxes(
            frame=annotated,
            snapshot=snapshot,
            is_intelligent=is_intelligent,
            timer_seconds=timer_seconds,
        )
        self._draw_stopline_label(
            frame=annotated,
            stop_line_y=stop_line_y,
        )
        return annotated

    def _shade_lane(self, frame, x1: int, x2: int, height: int, is_active_lane: bool, signal_state: str) -> None:
        overlay = frame.copy()
        if is_active_lane and signal_state == "green":
            color = (0, 80, 0)
        elif is_active_lane and signal_state == "yellow":
            color = (0, 140, 140)
        else:
            color = (0, 0, 80)
        cv2.rectangle(overlay, (x1, 0), (x2, height), color, -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

    def _draw_lane_status_boxes(
        self,
        frame,
        snapshot: SystemSnapshot,
        is_intelligent: bool,
        timer_seconds: int,
    ) -> None:
        if is_intelligent:
            lane_states = {
                1: snapshot.smart_lane_1_state,
                2: snapshot.smart_lane_2_state,
            }
        else:
            lane_states = {
                1: snapshot.traditional_lane_1_state,
                2: snapshot.traditional_lane_2_state,
            }

        box_width = 138
        box_height = 62
        start_x = 14
        start_y = 74
        gap = 12
        for index in (1, 2):
            x1 = start_x + (index - 1) * (box_width + gap)
            y1 = start_y
            x2 = x1 + box_width
            y2 = y1 + box_height
            state = lane_states[index]
            _, border_color = self._signal_card_colors(state)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (28, 28, 28), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)
            cv2.putText(
                frame,
                f"Lane {index}",
                (x1 + 10, y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                state.upper(),
                (x1 + 10, y1 + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            timer_text = f"{timer_seconds}s" if state in {"green", "yellow"} else "STOP"
            cv2.putText(
                frame,
                timer_text,
                (x1 + 10, y1 + 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            self._draw_signal_dot(frame, x2 - 16, y1 + box_height // 2, state)

    def _draw_stopline_label(self, frame, stop_line_y: int) -> None:
        cv2.rectangle(frame, (12, max(0, stop_line_y - 18)), (122, max(0, stop_line_y + 6)), (190, 30, 30), -1)
        cv2.putText(
            frame,
            "STOP LINE",
            (18, max(18, stop_line_y - 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def _draw_traffic_light(self, frame, x: int, y: int, active_state: str) -> None:
        housing_w = 34
        housing_h = 84
        radius = 10
        cv2.rectangle(frame, (x, y), (x + housing_w, y + housing_h), (30, 30, 30), -1)
        cv2.rectangle(frame, (x, y), (x + housing_w, y + housing_h), (180, 180, 180), 1)
        centers = [
            (x + housing_w // 2, y + 16, "red"),
            (x + housing_w // 2, y + 42, "yellow"),
            (x + housing_w // 2, y + 68, "green"),
        ]
        for cx, cy, lamp_state in centers:
            color = self._lamp_color(lamp_state, active_state)
            cv2.circle(frame, (cx, cy), radius, color, -1)
            cv2.circle(frame, (cx, cy), radius, (15, 15, 15), 1)

    def _draw_signal_dot(self, frame, x: int, y: int, state: str) -> None:
        color = {
            "green": (0, 220, 0),
            "yellow": (0, 255, 255),
            "red": (0, 0, 255),
        }.get(state, (120, 120, 120))
        cv2.circle(frame, (x, y), 8, color, -1)
        cv2.circle(frame, (x, y), 8, (15, 15, 15), 1)

    def _signal_card_colors(self, state: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        if state == "green":
            return (24, 50, 24), (0, 255, 0)
        if state == "yellow":
            return (24, 50, 50), (0, 255, 255)
        return (50, 24, 24), (0, 0, 255)

    def _lamp_color(self, lamp_state: str, active_state: str) -> tuple[int, int, int]:
        off = {
            "red": (40, 40, 90),
            "yellow": (40, 70, 90),
            "green": (40, 90, 40),
        }
        on = {
            "red": (0, 0, 255),
            "yellow": (0, 255, 255),
            "green": (0, 220, 0),
        }
        return on[lamp_state] if lamp_state == active_state else off[lamp_state]

    def _resize_to_fit(self, canvas):
        height, width = canvas.shape[:2]
        scale = min(
            self.max_window_width / width if width > 0 else 1.0,
            self.max_window_height / height if height > 0 else 1.0,
            1.0,
        )
        if scale >= 0.999:
            return canvas
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))
        return cv2.resize(canvas, (new_width, new_height), interpolation=cv2.INTER_AREA)

    def _build_status_panel(
        self,
        width: int,
        comparison: ComparisonMetrics,
        snapshot: SystemSnapshot,
    ):
        self.ensure_available()
        import numpy as np

        height = 152
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:] = (18, 18, 18)

        left_lines = [
            ("Experiment", True),
            (f"Timestamp: {snapshot.timestamp:.2f}s", False),
            (f"Detections: {snapshot.detections_count}", False),
            (f"Detected lane groups: {snapshot.detected_lane_count}", False),
            (f"Lane split x: {snapshot.lane_split_x:.0f}", False),
            (f"Vehicles analyzed: {snapshot.density_processed_total}", False),
        ]
        mid_lines = [
            ("Traditional Signal", True),
            (f"Lane: {snapshot.traditional_lane}", False),
            (f"State: {snapshot.traditional_signal_state}", False),
            (f"Lane 1: {snapshot.traditional_lane_1_state}", False),
            (f"Lane 2: {snapshot.traditional_lane_2_state}", False),
            (f"Timer: {snapshot.traditional_remaining_green}s", False),
            (f"Processed: {comparison.traditional_total_processed}", False),
        ]
        right_lines = [
            ("AI Predictive Signal", True),
            (f"Lane: {snapshot.smart_lane}", False),
            (f"State: {snapshot.smart_signal_state}", False),
            (f"Lane 1: {snapshot.smart_lane_1_state}", False),
            (f"Lane 2: {snapshot.smart_lane_2_state}", False),
            (f"Timer: {snapshot.smart_remaining_green}s", False),
            (f"Processed: {comparison.smart_total_processed}", False),
        ]

        self._draw_status_column(panel, 18, 28, left_lines)
        self._draw_status_column(panel, width // 3 + 8, 28, mid_lines)
        self._draw_status_column(panel, (2 * width) // 3 + 8, 28, right_lines)
        return panel

    def _draw_status_column(self, panel, x: int, start_y: int, lines: list[tuple[str, bool]]) -> None:
        y = start_y
        for text, is_header in lines:
            color = (255, 255, 255) if is_header else (220, 220, 220)
            scale = 0.72 if is_header else 0.52
            thickness = 2 if is_header else 1
            cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
            y += 28 if is_header else 21
