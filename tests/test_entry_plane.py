import numpy as np

from lodsampling.entry_plane import (entry_crossing, fit_margins, in_box, roll_angle,
                                     square_fit_margin, tilt_angle)


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    th = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _straight(T=40, start=0.05, stop=-0.03, off=(0.002, -0.001), R=np.eye(3), dt=0.05):
    """Tip moving along -a (side +1) at constant speed, fixed lateral offset in (u, v)."""
    s = np.linspace(start, stop, T)
    loc = np.c_[s, np.full(T, off[0]), np.full(T, off[1])]
    tip = loc @ R.T + [0.1, 0.2, 0.3]
    axis = np.tile(-R[:, 0], (T, 1))
    side = np.tile(R[:, 1], (T, 1))
    center = np.tile([0.1, 0.2, 0.3], (T, 1))
    return tip, axis, side, center, np.tile(R, (T, 1, 1)), s, abs(s[1] - s[0]) / dt


def test_crossing_time_offsets_speed():
    R = _rot([1, 2, 3], 37)
    tip, axis, side, center, Rs, s, v = _straight(R=R)
    ev = entry_crossing(tip, axis, side, center, Rs, face=0.005, eps=0.001)
    assert ev["reached"] and ev["sign"] == 1 and ev["through"]
    # interpolated crossing time puts the tip exactly on the plane s = 6 mm
    t = ev["t"]
    s_at = s[int(t)] + (t - int(t)) * (s[int(t) + 1] - s[int(t)])
    assert abs(s_at - 0.006) < 1e-9
    assert abs(ev["du"] - 0.002) < 1e-9 and abs(ev["dv"] + 0.001) < 1e-9
    assert abs(ev["speed"] - v) < 1e-9
    assert abs(ev["roll"]) < 1e-6 and ev["tilt"] < 1e-6


def test_other_side_and_window_and_gate():
    tip, axis, side, center, Rs, s, v = _straight(start=-0.05, stop=0.03)
    ev = entry_crossing(tip, -axis, side, center, Rs, face=0.005)
    assert ev["reached"] and ev["sign"] == -1
    # beside the hole -> no event
    tip2, *rest = _straight(off=(0.03, 0.0))
    assert not entry_crossing(tip2, *rest[:4], face=0.005)["reached"]
    # speed gate below the actual speed -> no event; above -> event
    tip, axis, side, center, Rs, s, v = _straight()
    assert not entry_crossing(tip, axis, side, center, Rs, face=0.005, speed_gate=0.5 * v)["reached"]
    assert entry_crossing(tip, axis, side, center, Rs, face=0.005, speed_gate=1.5 * v)["reached"]


def test_first_crossing_after_backout():
    # approach, back out, approach again: the first inward crossing is reported
    s = np.r_[np.linspace(0.03, 0.004, 10), np.linspace(0.004, 0.03, 5), np.linspace(0.03, -0.02, 10)]
    T = len(s)
    tip = np.c_[s, np.zeros(T), np.zeros(T)]
    ev = entry_crossing(tip, np.tile([-1, 0, 0.], (T, 1)), np.tile([0, 1, 0.], (T, 1)),
                        np.zeros((T, 3)), np.tile(np.eye(3), (T, 1, 1)), face=0.005)
    assert ev["frame"] < 10
    ev2 = entry_crossing(tip, np.tile([-1, 0, 0.], (T, 1)), np.tile([0, 1, 0.], (T, 1)),
                         np.zeros((T, 3)), np.tile(np.eye(3), (T, 1, 1)), face=0.005, skip=10)
    assert ev2["frame"] > 15


def test_roll_tilt():
    a = np.array([1.0, 0, 0])
    axis = -a
    side = _rot(axis, 30) @ np.array([0, 1.0, 0])
    assert abs(roll_angle(side, axis, [0, 1, 0]) - (-30)) < 1e-6 or abs(roll_angle(side, axis, [0, 1, 0]) - 30) < 1e-6
    assert abs(abs(roll_angle(_rot(axis, 80) @ [0, 1, 0], axis, [0, 1, 0])) - 10) < 1e-6   # square symmetry
    assert abs(tilt_angle(_rot([0, 0, 1], 5) @ axis, a) - 5) < 1e-6


def test_fit_margin_and_box():
    # aligned needle (half 5 mm) centred in a 16 mm hole: 3 mm per side
    assert np.allclose(square_fit_margin([0, 0], 0, 0.005, 0.008), [0.003, 0.003])
    # 45 deg roll widens the section to 7.07 mm half extent -> 0.93 mm
    assert np.allclose(square_fit_margin([0, 0], 45, 0.005, 0.008), 0.008 - 0.005 * np.sqrt(2))
    assert np.allclose(square_fit_margin([0.003, 0], 0, 0.005, 0.008), [0.0, 0.003])
    assert list(in_box([[0.0029, -0.0029], [0.0031, 0.0]], 0.003)) == [True, False]
    ev = dict(du=0.001, dv=0.0, roll=0.0, slope_u=0.1, slope_v=0.0)
    m_roll, m_tilt = fit_margins(ev, 0.005, 0.008, depth=0.010)
    assert np.allclose(m_roll, [0.002, 0.003]) and np.allclose(m_tilt, [0.001, 0.003])
