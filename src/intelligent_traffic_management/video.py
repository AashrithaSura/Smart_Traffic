from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
except ImportError:  # pragma: no cover - handled at runtime
    cv2 = None

from intelligent_traffic_management.media_utils import list_media_videos, preferred_media_dir


@dataclass(slots=True)
class VideoSource:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int


def ensure_opencv_available() -> None:
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is not installed. Install dependencies from requirements.txt to use video input."
        )


def resolve_video_path(video_name: str | None) -> Path:
    videos = list_media_videos()
    if not videos:
        raise FileNotFoundError(
            f"No supported videos found in {preferred_media_dir()}"
        )

    if video_name is None:
        return videos[0]

    requested = video_name.lower()
    for path in videos:
        if path.name.lower() == requested:
            return path

    raise FileNotFoundError(
        f"Video '{video_name}' was not found in {preferred_media_dir()}"
    )


def open_video_source(video_name: str | None) -> tuple[VideoSource, "cv2.VideoCapture"]:
    ensure_opencv_available()
    video_path = resolve_video_path(video_name)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    return (
        VideoSource(
            path=video_path,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
        ),
        capture,
    )
