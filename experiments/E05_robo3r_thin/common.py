"""Shared helpers: paths, model construction, deterministic data loading via Robo3R's own
dataset class (so resize / crop / intrinsics / masks are exactly theirs)."""
import os
import sys
import numpy as np
import torch

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REPO = os.path.join(PROJ, 'third_party', 'Robo3R')
DATA = os.path.join(PROJ, 'data', 'robo3r')
RES = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(PROJ, 'runs', 'E05_robo3r_thin')
WEIGHTS = {
    'robo3r_wq': os.path.join(DATA, 'weights', 'franka_wQpos.pth'),
    'robo3r_woq': os.path.join(DATA, 'weights', 'franka_woQpos.pth'),
    'pi3': os.path.join(DATA, 'weights', 'pi3.pth'),
}
SPLITS = {
    'notgrip': os.path.join(DATA, 'test', '1kScenes_not-in-gripper_test'),
    'grip': os.path.join(DATA, 'test', '1kScenes_in-gripper_test'),
}
os.environ.setdefault('XFORMERS_DISABLED', '1')
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def find_scene_root(split):
    """The tarball may extract into a nested dir; return the dir that holds scene_*."""
    root = SPLITS[split]
    for dirpath, dirnames, _ in os.walk(root):
        if any(d.startswith('scene_') for d in dirnames):
            return dirpath
    raise FileNotFoundError(root)


def _patch_sdpa():
    """Windows torch wheels ship no FlashAttention kernel; attention.py:103/255/370 force
    SDPBackend.FLASH_ATTENTION under bf16.  Allow the (exact) mem-efficient kernel too,
    without editing third-party code."""
    import types
    from torch.nn.attention import SDPBackend
    import robo3r.models.layers.attention as att
    att.SDPBackend = types.SimpleNamespace(
        FLASH_ATTENTION=[SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
        MATH=SDPBackend.MATH, EFFICIENT_ATTENTION=SDPBackend.EFFICIENT_ATTENTION)


def build_model(name, device='cuda'):
    _patch_sdpa()
    from robo3r.models.robo3r import Robo3R
    import gc
    fuse = name == 'robo3r_wq'
    model = Robo3R(fuse_robot_state=fuse).to(device)
    # same order and semantics as eval.py:92-93 (util/train_util.py:83-87:
    # load_state_dict(ckpt['model'], strict=False)): pi3 backbone first, then Robo3R.
    # mmap + GPU-resident model keeps host RAM low (RAM is shared with other sessions).
    for key in (['pi3'] if name == 'pi3' else ['pi3', name]):
        ck = torch.load(WEIGHTS[key], map_location='cpu', weights_only=False, mmap=True)
        model.load_state_dict(ck['model'], False)
        del ck
        gc.collect()
    return model.eval()


class _FixedViewRng:
    """Wraps numpy Generator so that dataset._get_views picks a chosen camera."""
    def __init__(self, rng):
        self.rng, self.view = rng, 0

    def permutation(self, n):
        return np.array([self.view])

    def __getattr__(self, k):
        return getattr(self.rng, k)


def make_dataset(split, paper_mode=False):
    """paper_mode=True reproduces eval.py's dataset string exactly (colour jitter +
    random rescale aug_crop=16 + random camera).  False = deterministic clean input."""
    from util.data_util import ThreeDP4MWAI
    root = find_scene_root(split)
    if paper_mode:
        ds = ThreeDP4MWAI(split='test', resolution=[(630, 476)], principal_point_centered=False,
                          aug_crop=16, transform='colorjitter+grayscale+gaublur',
                          data_norm_type='identity', ROOT=root, variable_num_views=True,
                          num_views=1, num_views_min=1, num_of_scenes=10000, seed=None)
    else:
        ds = ThreeDP4MWAI(split='test', resolution=[(630, 476)], principal_point_centered=False,
                          aug_crop=0, transform='imgnorm', data_norm_type='identity', ROOT=root,
                          variable_num_views=False, num_views=1, num_views_min=1,
                          num_of_scenes=10000, seed=None)
        ds._rng = _FixedViewRng(np.random.default_rng(0))
    return ds


def load_view(ds, scene, frame, cam):
    """One deterministic single-view sample (dict, numpy/tensors as in their pipeline)."""
    if isinstance(getattr(ds, '_rng', None), _FixedViewRng):
        ds._rng.view = cam
    elif not hasattr(ds, '_rng'):
        ds._rng = np.random.default_rng(scene * 10 + frame)
    views = ds._getitem_fn((scene * 10 + frame, 0, 0))
    return views[0]


def to_tensor_view(v):
    out = {}
    for k, x in v.items():
        if isinstance(x, np.ndarray):
            out[k] = torch.from_numpy(x)
        else:
            out[k] = x
    return out
