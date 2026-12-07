"""World-frame cross-view detection deduplication (pure logic).

Rules ported from the upstream zone_inspector accumulator: match by 3D
distance only (cross-class merges allowed), the highest confidence seen so
far decides the surviving label/confidence, snapshots filter out objects
with fewer than min_observations independent observations.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class AccumParams:
    dedup_radius_m: float = 0.6
    min_observations: int = 2
    max_age_s: float = 3600.0


@dataclass
class ObjectTrack:
    object_id: str
    label: str
    confidence: float
    position: List[float]
    first_seen: float
    last_seen: float
    observations: int = 1
    image_path: str = ''


class DetectionAccumulator:

    def __init__(self, params: Optional[AccumParams] = None,
                 start_index: int = 1) -> None:
        self.params = params or AccumParams()
        self._counter = itertools.count(start_index)
        self._tracks: Dict[str, ObjectTrack] = {}

    def _match(self, xyz) -> Optional[ObjectTrack]:
        best = None
        best_d2 = self.params.dedup_radius_m ** 2
        for track in self._tracks.values():
            d2 = ((track.position[0] - xyz[0]) ** 2
                  + (track.position[1] - xyz[1]) ** 2
                  + (track.position[2] - xyz[2]) ** 2)
            if d2 <= best_d2:
                best, best_d2 = track, d2
        return best

    def add(self, label: str, confidence: float, xyz,
            stamp_s: float) -> ObjectTrack:
        """Fold one world-frame detection into the accumulator."""
        track = self._match(xyz)
        if track is None:
            track = ObjectTrack(
                object_id=f'obj_{next(self._counter):03d}',
                label=label, confidence=confidence,
                position=[float(xyz[0]), float(xyz[1]), float(xyz[2])],
                first_seen=stamp_s, last_seen=stamp_s)
            self._tracks[track.object_id] = track
            return track
        if confidence > track.confidence:
            track.label = label
            track.confidence = confidence
        track.last_seen = stamp_s
        track.observations += 1
        return track

    def mark_image(self, object_id: str, image_path: str) -> None:
        track = self._tracks.get(object_id)
        if track is not None:
            track.image_path = image_path

    def prune(self, now: float) -> None:
        self._tracks = {
            oid: t for oid, t in self._tracks.items()
            if now - t.last_seen <= self.params.max_age_s}

    def snapshot(self, min_observations: Optional[int] = None) -> List[dict]:
        limit = self.params.min_observations if min_observations is None \
            else min_observations
        out = []
        for track in self._tracks.values():
            if track.observations < limit:
                continue
            out.append({
                'object_id': track.object_id,
                'label': track.label,
                'confidence': round(track.confidence, 3),
                'position_map': {'x': round(track.position[0], 3),
                                 'y': round(track.position[1], 3),
                                 'z': round(track.position[2], 3)},
                'zone_id': 'unknown',
                'image_path': track.image_path,
                'observations': track.observations,
                'first_seen': track.first_seen,
                'last_seen': track.last_seen,
            })
        out.sort(key=lambda d: d['object_id'])
        return out

    def __len__(self) -> int:
        return len(self._tracks)
