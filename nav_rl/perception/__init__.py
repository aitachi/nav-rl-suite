"""Perception cores (dedup; detector/projection live in the quadruped ws)."""
from .dedup import AccumParams, DetectionAccumulator

__all__ = ["AccumParams", "DetectionAccumulator"]
