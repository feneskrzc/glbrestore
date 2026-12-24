"""Time restore() and verify() on synthetic meshes with shuffled vertices and triangles.

Usage: python benchmarks/run.py. Prints a Markdown table. Each time is the median of 3 runs after one warm-up;
peak memory is what Python and NumPy allocate during a separate restore() run (tracemalloc).
"""
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from builder import cube_sphere, rigged_glb, source_glb  # noqa: E402

from glbrestore import Glb, __version__, restore  # noqa: E402
from glbrestore.verify import verify  # noqa: E402


def median(f):
    f()
    times = []
    for _ in range(3):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


print(f"glbrestore {__version__}, Python {platform.python_version()}, NumPy {np.__version__}, {platform.system()} {platform.machine()}\n")
print("| Triangles | Vertices | restore | verify | Peak memory in restore |\n|---:|---:|---:|---:|---:|")
for n in (10, 30, 65):
    m, rng = cube_sphere(n), np.random.default_rng(n)
    order = rng.permutation(len(m["P"]))
    T = np.argsort(order)[m["T"]][rng.permutation(len(m["T"]))]
    s, r = Glb.from_bytes(source_glb(m)), Glb.from_bytes(rigged_glb(m["P"][order], T))
    out = restore(s, r)[0]
    if not verify(s, r, out)["ok"]:
        sys.exit("verification failed")
    a, b = median(lambda: restore(s, r)), median(lambda: verify(s, r, out))  # noqa: B023
    tracemalloc.start()
    restore(s, r)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"| {len(T):,} | {len(order):,} | {a:.2f} s | {b:.2f} s | {peak / 1e6:.0f} MB |")
