"""Inspection report generation: JSON artifacts + markdown summary."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .viewpoints import point_in_polygon


def _zone_label_for(detection: dict, zones: List[dict]) -> str:
    if detection.get('zone_id') and detection['zone_id'] != 'unknown':
        return detection['zone_id']
    pos = detection.get('position_map') or {}
    x, y = pos.get('x'), pos.get('y')
    if x is None or y is None:
        return 'unknown'
    for zone in zones:
        polygon = [(p[0], p[1]) for p in zone.get('polygon', [])]
        if len(polygon) >= 3 and point_in_polygon(x, y, polygon):
            return zone.get('label', 'unknown')
    return 'unknown'


def write_report(report_dir: str,
                 zones_payload: dict,
                 detections_payload: dict,
                 meta: Optional[dict] = None) -> Dict[str, str]:
    """Write zones.json / detections.json / mission_report.md.

    Returns the artifact paths. detections_payload follows the perception
    snapshot contract: {"detections": [...]}; each detection carries label,
    confidence, position_map {x, y, z}, zone_id, image_path, observations.
    """
    meta = dict(meta or {})
    zones: List[dict] = zones_payload.get('zones', [])
    detections: List[dict] = detections_payload.get('detections', [])

    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    mission_dir = os.path.join(report_dir, f'mission_{stamp}')
    os.makedirs(mission_dir, exist_ok=True)

    for det in detections:
        det['zone_id'] = _zone_label_for(det, zones)

    zones_path = os.path.join(mission_dir, 'zones.json')
    detections_path = os.path.join(mission_dir, 'detections.json')
    report_path = os.path.join(mission_dir, 'mission_report.md')

    with open(zones_path, 'w', encoding='utf-8') as fh:
        json.dump(zones_payload, fh, indent=2, ensure_ascii=False)
    with open(detections_path, 'w', encoding='utf-8') as fh:
        json.dump(detections_payload, fh, indent=2, ensure_ascii=False)

    per_zone: Dict[str, List[dict]] = {}
    for det in detections:
        per_zone.setdefault(det['zone_id'], []).append(det)

    lines: List[str] = []
    lines.append('# Facility Inspection Report')
    lines.append('')
    lines.append(f'- Generated (UTC): {stamp}')
    lines.append(f'- Zones: {len(zones)}')
    lines.append(f'- Detections (deduplicated): {len(detections)}')
    if meta:
        for key, value in meta.items():
            lines.append(f'- {key}: {value}')
    lines.append('')
    lines.append('## Per-zone summary')
    lines.append('')
    lines.append('| Zone | Area (m2) | Detections | Labels |')
    lines.append('|------|-----------|------------|--------|')
    for zone in zones:
        label = zone.get('label', '?')
        area = zone.get('area_m2', 0.0)
        zone_dets = per_zone.get(label, [])
        labels = ', '.join(sorted({d.get('label', '?')
                                   for d in zone_dets})) or '-'
        lines.append(f'| {label} | {area:.1f} | {len(zone_dets)} '
                     f'| {labels} |')
    orphan = per_zone.get('unknown', [])
    if orphan:
        lines.append(f'| unknown | - | {len(orphan)} | outside zones |')
    lines.append('')
    lines.append('## Detections')
    lines.append('')
    if detections:
        lines.append('| ID | Label | Conf | Map position (x, y) | Zone | '
                     'Obs | Evidence |')
        lines.append('|----|-------|------|----------------------|------|'
                     '-----|----------|')
        for det in detections:
            pos = det.get('position_map') or {}
            lines.append(
                f"| {det.get('object_id', '-')} "
                f"| {det.get('label', '?')} "
                f"| {det.get('confidence', 0.0):.2f} "
                f"| ({pos.get('x', 0.0):.2f}, {pos.get('y', 0.0):.2f}) "
                f"| {det.get('zone_id', 'unknown')} "
                f"| {det.get('observations', 0)} "
                f"| {det.get('image_path', '-')} |")
    else:
        lines.append('_No detections accumulated._')
    with open(report_path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')

    return {'mission_dir': mission_dir, 'zones': zones_path,
            'detections': detections_path, 'report': report_path}
