# Facility Inspection Report

- Generated (UTC): 20261207_024839
- Zones: 2
- Detections (deduplicated): 8
- map: synthetic SLAM occupancy grid 12m x 12m @ 0.05m
- frontier_clusters: 2
- first_goal: [4.03, -1.97]
- unknown_ratio: 0.306
- zones: 2
- spin_speed_rad_s: 0.4

## Per-zone summary

| Zone | Area (m2) | Detections | Labels |
|------|-----------|------------|--------|
| zone_01 | 13.3 | 4 | fire_extinguisher, toolcart |
| zone_02 | 13.0 | 2 | exit_sign, toolcart |
| unknown | - | 2 | outside zones |

## Detections

| ID | Label | Conf | Map position (x, y) | Zone | Obs | Evidence |
|----|-------|------|----------------------|------|-----|----------|
| obj_001 | toolcart | 0.71 | (2.00, 3.77) | zone_01 | 1 |  |
| obj_002 | toolcart | 0.61 | (0.94, 3.48) | zone_01 | 1 |  |
| obj_003 | fire_extinguisher | 0.76 | (2.24, 1.90) | zone_01 | 1 |  |
| obj_004 | fire_extinguisher | 0.86 | (1.23, 1.84) | zone_01 | 1 |  |
| obj_005 | fire_extinguisher | 0.79 | (7.98, 4.19) | unknown | 1 |  |
| obj_006 | toolcart | 0.82 | (6.69, 3.24) | zone_02 | 1 |  |
| obj_007 | toolcart | 0.76 | (8.88, 3.76) | unknown | 1 |  |
| obj_008 | exit_sign | 0.69 | (6.56, 1.51) | zone_02 | 1 |  |
