"""Work around a dtype mismatch in sapien 3.0.3 (Windows, numpy 2.x).

simsense_component.py:217 passes float64 ndarrays (registration matrices a1..a3)
and 1-element arrays (b[0..2]) to DepthSensorEngine, whose binding only accepts
float32 arrays and Python floats. We wrap the constructor in the module namespace
to cast arguments; the installed package itself is not modified.
"""
import numpy as np
import sapien.sensor.simsense_component as _sc

_Orig = _sc.DepthSensorEngine


def _cast(a):
    if isinstance(a, np.ndarray):
        if a.size == 1 and a.ndim <= 1:
            return float(a.reshape(-1)[0])
        return np.ascontiguousarray(a, dtype=np.float32)
    if isinstance(a, (np.floating,)):
        return float(a)
    if isinstance(a, (np.integer,)):
        return int(a)
    if isinstance(a, (np.bool_,)):
        return bool(a)
    return a


def _patched(*args):
    return _Orig(*[_cast(a) for a in args])


_sc.DepthSensorEngine = _patched
