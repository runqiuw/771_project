# E09 · Demo audit with an entry-plane metric (Threading D1 / Square D1, no training)

2026-10-21 · code `experiments/E09_demo_audit/` (`extract.py`, `analyze.py`, `probe.py`) · metric `src/lodsampling/entry_plane.py` (tests `tests/test_entry_plane.py`, 5 pass) · tables [tables.md](tables.md) · figures `figs/` · per-frame data `runs/E09_demo_audit/`

**Type: frozen.** Written by the main session from the subagent's returned report (subagents return text; the numbers are in tables.md).

## 0. Verdict

**The demos are not aligned before contact.** At an entry plane 1 mm outside the opening, demo error is about 4× the 3 mm clearance in Threading and about 1.5× the 6.75 mm clearance in Square. Policy failures at a pre-contact endpoint therefore cannot be attributed to perception. To use the metric, put the plane at or inside the opening (ε ≤ 0), or use demos that are precise before contact.

## 1. Metric

- Plane at margin ε outside the opening, normal = hole axis (Threading: ring geoms `tripod_obj_ring_*`, `ring_tripod.py:70,76-79,113`; 16×16 mm square hole of 4 × 10 mm blocks, depth 10 mm). Needle = `needle_obj_needle` box (`needle.py:71`, half-size 0.005×0.06×0.005); tip = free end.
- At the first inward crossing: offsets along the two in-plane axes (per-axis box test against the clearance), roll about the needle axis, tilt vs hole axis, tip speed (gate optional). Reach rate reported separately; virtual boxes 3 / 1 / 0.5 mm.
- States replayed through robomimic (`env_robosuite.py:181-190`); MimicGen waypoint and task config cited at `waypoint.py:383-386`, `threading.json:59-64`.

## 2. Threading D1 (1000 demos)

| quantity | value |
|---|---|
| reach rate (ε = 1 mm) | 0.996 |
| inside 3 / 1 / 0.5 mm box | 0.036 / 0.003 / 0.000 |
| worst-axis offset | p50 12.2 mm, p90 22.7 mm (hole half-width 8 mm); bias (−6.0, +4.2) mm |
| roll / tilt / tip speed at crossing | p50 6.5° / 6.2° / 0.06 m/s |
| crossing before needle–ring contact | 0.99 (contact follows ~1 frame later) |
| inward crossings per demo | p50 2; first contact → tip through: 25 frames |
| through without touching the ring | 0.4 % |

- **How demos insert:** the tip lands on the ring face and slides in (`figs/threading_traces.png`, demos 0–2).
- **Speed gate:** inside 3 mm rises only from 0.036 (no gate) to 0.078 at ≤ 0.02 m/s, while reach falls to 0.05.
- **Plane position:** ε = 0 (ring face) → 31 % inside 3 mm; plane 2 mm inside the opening → 73 %.
- **Cause:** not grasp variation, not tripod pose (all correlations < 0.13). Offsets fall in two clusters, consistent with MimicGen replaying a few source approaches (source indices are not stored; a guess).
- **Slip after lift** (tip in the gripper frame): drift p50 8.8 mm, p90 26 mm, settles ~35 frames (1.75 s) after lift; 42 % of demos drift > 10 mm. The gripper never opens.

## 3. Square D1 (1000 demos)

- **Clearance:** nut hole 45.5 mm, peg 32 mm (`square-nut.xml:9-12`, `pegs_arena.xml:45-46`) → 6.75 mm per side. Peg yaw does not vary across these demos (an earlier claim that `nut_assembly.py:286-300` randomises it does not hold).
- Reach 0.966; inside 3 / 1 mm box 0.066 / 0.008; worst-axis offset p50 10.2 mm.
- Fits through the hole: 0.17 on offset + roll, 0.08 with tilt.
- Crossing before nut–peg contact 0.70; 98 % go in on the first crossing; 58 % reach the bottom with no contact.
- Slip p50 3.3 mm, settles within ~24 frames. The nut is released after the crossing, so the grasp analysis and the 108 mm p99 slip are meaningless for Square.

## 4. Cost, disk, R8

- Threading extraction 9 min, Square 13 min; analysis seconds.
- Disk ≈ 76 MB in `runs/E09_demo_audit/` (estimate).
- R8: WSL `.cache` 1677 MB, `.local` 740 MB, `%LOCALAPPDATA%\pip` 9 MB, `%USERPROFILE%\.cache` 2257 MB — unchanged. Nothing written outside the project.
- Slip and noise claims cite no line numbers.
