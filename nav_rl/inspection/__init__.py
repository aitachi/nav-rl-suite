"""SLAM-map inspection pipeline (offline demo core, ROS-free).

Cores are ported one-to-one from the quadruped_inspection_ws ROS 2
workspace (frontier exploration / zone segmentation / viewpoints / reports)
so the full pipeline runs on a synthetic SLAM map without any middleware;
the ROS deployment lives in that workspace.
"""
from .frontiers_core import cluster_frontiers, frontier_mask, select_goal
from .zones_core import segment, zones_to_json
from .viewpoints import sample_viewpoints

__all__ = ['cluster_frontiers', 'frontier_mask', 'select_goal',
           'segment', 'zones_to_json', 'sample_viewpoints']
