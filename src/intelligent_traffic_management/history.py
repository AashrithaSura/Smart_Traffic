from __future__ import annotations

from collections import deque

from intelligent_traffic_management.models import TrafficRecord


class TrafficHistoryBuffer:
    def __init__(self, limit: int) -> None:
        self._records: deque[TrafficRecord] = deque(maxlen=limit)

    def append(self, record: TrafficRecord) -> None:
        self._records.append(record)

    def values_for_lane(self, lane_id: int) -> list[float]:
        if lane_id == 1:
            return [record.lane1_density for record in self._records]
        return [record.lane2_density for record in self._records]

    def as_list(self) -> list[TrafficRecord]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)
