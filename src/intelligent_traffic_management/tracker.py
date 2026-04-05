from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Track:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    age: int = 0
    hits: int = 1
    label: str = "car"

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


class SimpleTracker:
    """Lightweight SORT-style tracker fallback based on IoU matching."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 10) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.next_track_id = 1
        self.tracks: list[Track] = []

    def update(
        self,
        detections: list[tuple[float, float, float, float, str]],
    ) -> list[Track]:
        updated_tracks: list[Track] = []
        unmatched_tracks = list(self.tracks)
        used_track_ids: set[int] = set()

        for x1, y1, x2, y2, label in detections:
            best_track: Track | None = None
            best_score = 0.0
            for track in unmatched_tracks:
                if track.track_id in used_track_ids:
                    continue
                score = iou((x1, y1, x2, y2), (track.x1, track.y1, track.x2, track.y2))
                if score > best_score:
                    best_score = score
                    best_track = track

            if best_track is not None and best_score >= self.iou_threshold:
                best_track.x1 = x1
                best_track.y1 = y1
                best_track.x2 = x2
                best_track.y2 = y2
                best_track.label = label
                best_track.age = 0
                best_track.hits += 1
                updated_tracks.append(best_track)
                used_track_ids.add(best_track.track_id)
            else:
                new_track = Track(
                    track_id=self.next_track_id,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    label=label,
                )
                self.next_track_id += 1
                updated_tracks.append(new_track)

        surviving_tracks: list[Track] = []
        updated_track_ids = {track.track_id for track in updated_tracks}
        for track in self.tracks:
            if track.track_id in updated_track_ids:
                continue
            track.age += 1
            if track.age <= self.max_age:
                surviving_tracks.append(track)

        self.tracks = updated_tracks + surviving_tracks
        return list(self.tracks)
