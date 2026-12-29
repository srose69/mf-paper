# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Process-parallel map for the analysis scripts: fork (Linux), so that closures and the loaded tensors are shared with the workers.
Not to be used after CUDA has been initialised in the process."""
import os, multiprocessing as mp
_FN = None
def _call(x): return _FN(x)
def pmap(fn, items, workers=None):
    global _FN
    items = list(items); workers = min(len(items), workers or len(os.sched_getaffinity(0)))
    if workers <= 1: return [fn(x) for x in items]
    _FN = fn
    with mp.get_context("fork").Pool(workers) as p: return p.map(_call, items, chunksize=1)
