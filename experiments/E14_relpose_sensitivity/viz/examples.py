"""The 12 hand-picked rollouts (policy vs expert on the same start state) and why each was picked.
Stage labels are analyze.py's (tables.md); numbers quoted in `why` come from the logs (see index)."""

# (seed, split, category, why)
EXAMPLES = [
    (200000, "test", "success", "Cleanest held-out success: no ring contact, entry offset (1.9, 2.5) mm, 67 steps vs expert 84. "
                                "Shows what 'working' looks like (approach side +1)."),
    (200048, "test", "success", "Held-out success from the harder approach side (-1: needle must sweep over the ring and "
                                "come back through it). Entry (-3.5, -0.6) mm, tilt 2.9°, brief ring contact (5 steps)."),
    (200092, "test", "success", "Success only after rubbing: 73 contact steps, 147 steps to success (expert 63). Shows a "
                                "recovery, i.e. the policy can escape a jam sometimes."),
    (200074, "test", "contact", "The puzzling failure: entry offset (0.4, 3.0) mm and tilt 0.8° at the plane, i.e. almost "
                                "aligned, yet 148 steps of ring contact and no success."),
    (200019, "test", "contact", "Large lateral miss at the entry plane (+28.7 mm in u), side -1. Typical of the failures "
                                "with the biggest entry error."),
    (200020, "test", "contact", "Large tilt at the entry plane (61.6°): the needle meets the ring crosswise, not axially."),
    (200011, "test", "contact", "Longest rub among moderate-error failures: 125 contact steps with entry offset "
                                "(-8.6, -5.2) mm, tilt 3.0°, side +1. A 'rub until the horizon' case."),
    (200026, "test", "not_reached", "Never enters the plane and never touches the ring: stalls at ~37 mm in front of the "
                                    "entry face (side +1)."),
    (200014, "test", "not_reached", "No contact, but the tip drifts away: ends ~185 mm past the ring plane, 116 mm to the "
                                    "side (side -1)."),
    (100001, "train", "train success", "Training-init success (seed is one of the 100 training demos), side +1: the policy "
                                       "reproduces the expert's path almost exactly (entry offset 0.1 mm)."),
    (100009, "train", "train success", "Training-init success, side -1 (the harder side): zero ring contact, entry "
                                       "(-1.0, -0.2) mm, tilt 0.3°."),
    (100032, "train", "train failure", "One of the 5/48 training-init failures (side -1): entry offset (-6.9, -1.8) mm, "
                                       "55 contact steps."),
]
