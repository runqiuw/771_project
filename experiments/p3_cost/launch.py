"""Run an Adapt3R script unchanged, with multiprocessing listeners on abstract AF_UNIX sockets.

TMPDIR points into the project on /mnt/d (drvfs), which cannot host AF_UNIX socket files. PyTorch
DataLoader workers hand tensors to the main process by passing fds through a multiprocessing
Listener whose address is a socket file in TMPDIR, so they crash with OSError: [Errno 95]. Linux
abstract socket addresses (leading NUL byte) have no filesystem entry, so nothing is written
anywhere. Usage: python launch.py <script.py> <args...>"""
import itertools
import multiprocessing.connection as mpc
import os
import runpy
import sys

_counter = itertools.count()
_orig = mpc.arbitrary_address


def _abstract_address(family):
    if family == "AF_UNIX":
        return f"\0listener-{os.getpid()}-{next(_counter)}"
    return _orig(family)


mpc.arbitrary_address = _abstract_address
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
