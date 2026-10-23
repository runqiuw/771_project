"""E12: low-dim-only observation encoder for Adapt3R's DiffusionPolicy (no point cloud, no image).

Concatenates every key in shape_meta.observation.lowdim (here robot proprio + MimicGen's 28-d
`object` vector: needle pos/quat, tripod pos/quat, gripper->needle, gripper->tripod) and runs one
MLP. Same interface as PointCloudBaseEncoder._encode_lowdim (adapt3r/algos/encoders/
point_cloud_base.py:175-184): forward returns (perception list, lowdim list), one tensor per frame.
The perception list holds a zero-width tensor so DiffusionPolicy.get_cond's torch.cat still works;
n_out_perception = 0, so obs_proj sees only the low-dim embedding.
Used via hydra: algo.encoder._target_=lowdim_encoder.LowdimEncoder (see train.sh).
"""
import einops
import torch

from adapt3r.algos.encoders.base import BaseEncoder
from adapt3r.algos.utils.misc import weight_init


class LowdimEncoder(BaseEncoder):
    def __init__(self, lowdim_encoder_factory, **kwargs):
        # drop point-cloud/image-only kwargs that the shared encoder config passes in
        for k in ("num_points", "task_suite_name", "task_benchmark_name", "do_rgb", "do_hand_crop",
                  "pointcloud_extractor_factory", "backbone_type", "load_image", "load_depth",
                  "task_embedding_format"):
            kwargs.pop(k, None)
        super().__init__(**kwargs)
        d = sum(self.shape_meta["observation"]["lowdim"].values())
        self.lowdim_encoder = lowdim_encoder_factory(d)
        self.lowdim_encoder.apply(weight_init)
        self.n_out_lowdim = 1
        self.d_out_lowdim = self.lowdim_encoder.out_channels

    def forward(self, data, obs_key):
        obs = data[obs_key]
        x = torch.cat([obs[k] for k in self.shape_meta["observation"]["lowdim"]], dim=-1).float()
        h = self.lowdim_encoder(x)
        lowdim = list(einops.rearrange(h, "b fs d -> fs b d"))
        empty = [h.new_zeros(h.shape[0], 0) for _ in lowdim]
        return empty, lowdim
