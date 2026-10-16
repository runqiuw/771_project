"""lodsampling: point-budget samplers for point-cloud manipulation policies.

All samplers share the interface
    sampler(points[M, 3+C], cam_id[M], ee_pos[3], seg_mask[M] | None, N, **kw) -> idx[N]
"""
from .fps import fps, weighted_fps
from .metrics import coverage, nearest_dist, points_on_target
from .samplers import SAMPLERS, get_sampler, sample

__all__ = ["fps", "weighted_fps", "SAMPLERS", "get_sampler", "sample",
           "nearest_dist", "points_on_target", "coverage"]
