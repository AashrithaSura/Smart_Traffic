from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from intelligent_traffic_management.config import (
    DetectorConfig,
    PredictorConfig,
    SignalTimingConfig,
    SimulationConfig,
)
from intelligent_traffic_management.controller import TrafficManagementSystem
from intelligent_traffic_management.detector import DemoDetector, build_detector
from intelligent_traffic_management.export import export_history_csv, export_summary_csv
from intelligent_traffic_management.media_utils import (
    legacy_media_dir,
    list_media_videos,
    preferred_media_dir,
)
from intelligent_traffic_management.render import DashboardRenderer
from intelligent_traffic_management.simulation import run_four_way_simulation
from intelligent_traffic_management.video import open_video_source


def run_demo(system: TrafficManagementSystem, detector: DemoDetector) -> None:
    for step in range(1, 21):
        detections = detector.detect(frame=None, frame_index=step)
        snapshot = system.process_timestep(
            timestamp=float(step),
            detections=detections,
            lane_split_x=0.0,
            detected_lane_count=2,
            stop_line_y=120.0,
        )
        system.snapshots.append(snapshot)

        print(f"Step {step:02d}")
        print(
            "  Current density  | lane1={:.1f} lane2={:.1f}".format(
                snapshot.lane1_density,
                snapshot.lane2_density,
            )
        )
        print(
            "  Predicted density| lane1={:.1f} lane2={:.1f}".format(
                snapshot.predicted_lane1_density,
                snapshot.predicted_lane2_density,
            )
        )
        print(
            "  Traditional      | lane={} timer={}s".format(
                snapshot.traditional_lane,
                snapshot.traditional_remaining_green,
            )
        )
        print(
            "  Intelligent      | lane={} timer={}s".format(
                snapshot.smart_lane,
                snapshot.smart_remaining_green,
            )
        )
        print(
            "  Processed totals | traditional={} intelligent={}".format(
                snapshot.traditional_processed_total,
                snapshot.smart_processed_total,
            )
        )


def run_video_mode(
    system: TrafficManagementSystem,
    detector_name: str,
    detector_config: DetectorConfig,
    video_name: str | None,
    max_frames: int | None,
    show_dashboard: bool,
    show_max_width: int,
    show_max_height: int,
    fill_window: bool,
) -> None:
    source, capture = open_video_source(video_name)
    detector = build_detector(detector_name, detector_config)
    renderer = (
        DashboardRenderer(
            detector_config=detector_config,
            max_window_width=show_max_width,
            max_window_height=show_max_height,
            fill_window=fill_window,
        )
        if show_dashboard
        else None
    )
    print(f"Using video: {source.path.name}")
    print(
        "Video details: {}x{}, fps={:.2f}, frames={}".format(
            source.width,
            source.height,
            source.fps,
            source.frame_count,
        )
    )
    print(f"Detector mode: {detector_name}")
    print("Frame processing started. Motion mode is a temporary bridge until YOLO + SORT are integrated.")
    print("-" * 45)

    frame_index = 0
    try:
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break

            success, frame = capture.read()
            if not success:
                break

            frame_index += 1
            timestamp = frame_index / source.fps if source.fps > 0 else float(frame_index)
            detections = detector.detect(frame=frame, frame_index=frame_index)
            lane_split_x = getattr(detector, "current_lane_split_x", source.width / 2)
            snapshot = system.process_timestep(
                timestamp=timestamp,
                detections=detections,
                lane_split_x=lane_split_x,
                detected_lane_count=getattr(detector, "current_detected_lane_count", 0),
                stop_line_y=source.height * detector_config.stop_line_ratio,
            )
            system.snapshots.append(snapshot)
            comparison = system.build_comparison()

            if renderer is not None:
                lane_guides = list(getattr(detector, "current_lane_guides", []))
                canvas = renderer.draw(
                    frame=frame,
                    detections=detections,
                    snapshot=snapshot,
                    comparison=comparison,
                    lane_guides=lane_guides,
                )
                key = renderer.show(canvas)
                if key == ord("q"):
                    break

            if frame_index <= 5 or frame_index % 30 == 0:
                print(
                    "Frame {:04d} | detections={} | split_x={:.0f} | current lane1={:.1f} lane2={:.1f} | predicted lane1={:.1f} lane2={:.1f} | smart lane={} timer={}s".format(
                        frame_index,
                        len(detections),
                        snapshot.lane_split_x,
                        snapshot.lane1_density,
                        snapshot.lane2_density,
                        snapshot.predicted_lane1_density,
                        snapshot.predicted_lane2_density,
                        snapshot.smart_lane,
                        snapshot.smart_remaining_green,
                    )
                )
    finally:
        capture.release()
        if renderer is not None:
            renderer.close()

    print("-" * 45)
    print(f"Processed frames: {frame_index}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Intelligent Traffic Management System"
    )
    parser.add_argument(
        "--video",
        type=str,
        help="Video filename from the project media folder",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit for processed frames",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="demo",
        choices=["demo", "motion", "yolo"],
        help="Detection mode used during video processing",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11n.pt",
        help="YOLO weights path used when detector is set to yolo",
    )
    parser.add_argument(
        "--predictor",
        type=str,
        default="moving_average",
        choices=["moving_average", "pseudo_lstm"],
        help="Prediction mode for intelligent signal control",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show a live OpenCV dashboard during video processing",
    )
    parser.add_argument(
        "--show-max-width",
        type=int,
        default=1500,
        help="Maximum dashboard window width",
    )
    parser.add_argument(
        "--show-max-height",
        type=int,
        default=900,
        help="Maximum dashboard window height",
    )
    parser.add_argument(
        "--fill-window",
        action="store_true",
        help="Allow the dashboard to stretch and fill the window when resized or maximized",
    )
    parser.add_argument(
        "--incoming-ratio",
        type=float,
        default=0.5,
        help="Vertical ratio separating incoming and outgoing traffic regions",
    )
    parser.add_argument(
        "--stop-line-ratio",
        type=float,
        default=0.48,
        help="Vertical ratio for the incoming stop line",
    )
    parser.add_argument(
        "--min-contour-area",
        type=int,
        default=900,
        help="Minimum contour area for motion detection",
    )
    parser.add_argument(
        "--disable-auto-lane",
        action="store_true",
        help="Disable automatic lane split estimation",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default="outputs",
        help="Directory for CSV exports",
    )
    parser.add_argument(
        "--simulate-4way",
        action="store_true",
        help="Run the extra 4-way intersection simulation mode using this project's logic",
    )
    parser.add_argument(
        "--simulate-4way-lite",
        action="store_true",
        help="Alias for the in-project 4-way simulation",
    )
    parser.add_argument(
        "--simulate-4way-repo",
        action="store_true",
        help="Run the original reference repo simulation as a separate visual reference",
    )
    return parser


def run_reference_four_way_simulation() -> None:
    repo_simulation_dir = Path(__file__).resolve().parent / "reference_repo" / "Code" / "YOLO" / "darkflow"
    simulation_script = repo_simulation_dir / "simulation.py"
    if not simulation_script.exists():
        raise FileNotFoundError(f"Reference simulation not found: {simulation_script}")
    subprocess.run([sys.executable, str(simulation_script)], cwd=str(repo_simulation_dir), check=True)


def main() -> None:
    args = build_argument_parser().parse_args()

    simulation_config = SimulationConfig(history_limit=120, prediction_window=10)
    detector_config = DetectorConfig()
    detector_config.yolo_weights_path = args.weights
    detector_config.incoming_split_ratio = args.incoming_ratio
    detector_config.stop_line_ratio = args.stop_line_ratio
    detector_config.min_contour_area = args.min_contour_area
    detector_config.auto_lane_detection = not args.disable_auto_lane
    predictor_config = PredictorConfig(
        predictor_mode=args.predictor,
        moving_average_window=simulation_config.prediction_window,
    )
    signal_config = SignalTimingConfig(
        traditional_green_seconds=60,
        yellow_seconds=3,
        smart_min_green_seconds=10,
        smart_max_green_seconds=60,
        smart_base_green_seconds=10,
        smart_density_scale=4.0,
    )

    system = TrafficManagementSystem(
        simulation_config=simulation_config,
        signal_config=signal_config,
        predictor_config=predictor_config,
    )

    if args.simulate_4way or args.simulate_4way_lite:
        run_four_way_simulation(
            signal_config=signal_config,
            predictor_config=predictor_config,
            show=args.show,
            max_steps=args.max_frames,
        )
        return

    if args.simulate_4way_repo:
        run_reference_four_way_simulation()
        return

    videos = list_media_videos()

    print("Intelligent Traffic Management")
    print("-" * 45)
    print(f"Preferred media folder: {preferred_media_dir()}")
    if not preferred_media_dir().exists():
        print("Top-level media folder does not exist yet. It has been scaffolded for you.")
    if videos:
        print("Detected media files:")
        for video_path in videos:
            print(f"  - {video_path.name}")
    else:
        print("No video files found yet.")
        print(f"Add videos to: {preferred_media_dir()}")
        print(f"Legacy fallback folder: {legacy_media_dir()}")
    print("-" * 45)
    print(
        "Experiment settings: detector={} predictor={} incoming_ratio={:.2f} stop_line_ratio={:.2f} auto_lane={}".format(
            args.detector,
            args.predictor,
            detector_config.incoming_split_ratio,
            detector_config.stop_line_ratio,
            detector_config.auto_lane_detection,
        )
    )
    print(
        "Detection tuning: min_area={} tracker_iou={:.2f} tracker_age={} min_hits={}".format(
            detector_config.min_contour_area,
            detector_config.motion_tracker_iou_threshold,
            detector_config.motion_tracker_max_age,
            detector_config.motion_min_track_hits,
        )
    )
    print("-" * 45)

    if args.video:
        try:
            run_video_mode(
                system,
                detector_name=args.detector,
                detector_config=detector_config,
                video_name=args.video,
                max_frames=args.max_frames,
                show_dashboard=args.show,
                show_max_width=args.show_max_width,
                show_max_height=args.show_max_height,
                fill_window=args.fill_window,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            print(f"Video mode unavailable: {error}")
            print("Falling back to demo mode.")
            print("-" * 45)
            run_demo(system, detector=DemoDetector())
    else:
        run_demo(system, detector=DemoDetector())

    comparison = system.build_comparison()
    print("-" * 45)
    print("Final comparison")
    print(f"  Vehicles analyzed: {comparison.density_processed_total}")
    print("  Operating mode: Signal Comparison Mode")
    print(
        "  Traditional processed: {}".format(
            comparison.traditional_total_processed
        )
    )
    print("  Intelligent processed: {}".format(comparison.smart_total_processed))
    print("  Improvement: {:.2f}%".format(comparison.improvement_percentage))
    print(
        "  Traditional lane service: lane1={} lane2={}".format(
            comparison.traditional_lane_1_served,
            comparison.traditional_lane_2_served,
        )
    )
    print(
        "  Intelligent lane service: lane1={} lane2={}".format(
            comparison.smart_lane_1_served,
            comparison.smart_lane_2_served,
        )
    )
    if system.snapshots:
        last_snapshot = system.snapshots[-1]
        print("Final signal details")
        print(f"  Detected lane groups: {last_snapshot.detected_lane_count}")
        print(f"  Traditional lane states: lane1={last_snapshot.traditional_lane_1_state} lane2={last_snapshot.traditional_lane_2_state}")
        print(f"  AI lane states: lane1={last_snapshot.smart_lane_1_state} lane2={last_snapshot.smart_lane_2_state}")
        print(f"  Current density: lane1={last_snapshot.lane1_density:.1f} lane2={last_snapshot.lane2_density:.1f}")
        print(f"  Predicted density: lane1={last_snapshot.predicted_lane1_density:.1f} lane2={last_snapshot.predicted_lane2_density:.1f}")

    export_dir = Path(args.export_dir)
    history_output = export_dir / "traffic_history.csv"
    summary_output = export_dir / "comparison_summary.csv"
    export_history_csv(
        output_path=history_output,
        records=system.get_history_records(),
        snapshots=system.snapshots,
    )
    export_summary_csv(
        output_path=summary_output,
        comparison=comparison,
        detector_name=args.detector,
        predictor_name=args.predictor,
        signal_config=signal_config,
        detector_config=detector_config,
        predictor_config=predictor_config,
        video_name=args.video,
    )
    print(f"  Exported history: {history_output}")
    print(f"  Exported summary: {summary_output}")


if __name__ == "__main__":
    main()
