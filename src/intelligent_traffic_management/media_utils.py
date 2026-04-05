from __future__ import annotations

from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg"}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def preferred_media_dir() -> Path:
    return project_root() / "media"


def legacy_media_dir() -> Path:
    return Path(__file__).resolve().parent / "media"


def list_media_videos() -> list[Path]:
    for folder in (preferred_media_dir(), legacy_media_dir()):
        if not folder.exists():
            continue
        videos = sorted(
            path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
        if videos:
            return videos
    return []
