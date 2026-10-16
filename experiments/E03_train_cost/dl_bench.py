"""Time one pass of Adapt3R's training DataLoader alone (no model) to see if data loading is the bottleneck.
Usage (from third_party/Adapt3R): python dl_bench.py <num_workers> <max_batches> <hydra overrides...>"""
import sys, time
import hydra, torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
import adapt3r.utils.utils as utils

OmegaConf.register_new_resolver("eval", eval, replace=True)
nw, maxb, overrides = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
with hydra.initialize(config_path="../../third_party/Adapt3R/config", version_base=None):
    cfg = hydra.compose(config_name="train.yaml", overrides=overrides)
ds = utils.make_dataset(cfg)
dl_cfg = OmegaConf.to_container(cfg.train_dataloader, resolve=True)
dl_cfg.update(num_workers=nw, persistent_workers=nw > 0, multiprocessing_context="fork" if nw > 0 else None)
dl = instantiate(dl_cfg, dataset=ds)
t0 = time.time(); n = 0
for i, b in enumerate(dl):
    if i == 0:
        t_first = time.time() - t0
        t1 = time.time()
    n += 1
    if n >= maxb:
        break
dt = time.time() - t1
print(f"DLBENCH workers={nw} batches={n} of {len(dl)} first_batch_s={t_first:.1f} s_per_batch={dt / max(n - 1, 1):.3f} est_epoch_min={dt / max(n - 1, 1) * len(dl) / 60:.2f}")
